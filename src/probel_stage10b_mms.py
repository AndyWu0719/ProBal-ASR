"""Raw MMS-300M + the frozen ESPnet/S3PRL CTC downstream architecture.

Only construction differs from the historical frontend: metadata are read from
the HF config instead of inferred by a pseudo-wave forward. The actual upstream,
featurizer and frontend forward implementations are inherited unchanged.
"""
import argparse
import json
from pathlib import Path

import torch
import yaml
from s3prl import hub
from s3prl.nn import Featurizer, S3PRLUpstream
from espnet2.asr.frontend.abs_frontend import AbsFrontend
from espnet2.asr.frontend.s3prl import S3prlFrontend

REPOSITORY = "facebook/mms-300m"
REVISION = "4ee317ce793c53dbc041fc4376c7558292dd38dc"
WEIGHT_SHA256 = "b20cf117906cdbe67b4bc364b4e620a0a7bd7dbe8ccf01214c1dd14e2c46f39e"
VERSION = "stage10b_mms_feedback_transfer_v1"


class MetadataMmsUpstream(S3PRLUpstream):
    """Use the same HF expert and S3PRL forward, without constructor inference."""

    def __init__(self, path_or_url, normalize=False):
        torch.nn.Module.__init__(self)
        path = Path(path_or_url)
        receipt = json.loads((path / "asset_provenance.json").read_text())
        assert receipt["repository"] == REPOSITORY and receipt["revision"] == REVISION
        assert receipt["files"]["pytorch_model.bin"]["sha256"] == WEIGHT_SHA256
        assert (path / "pytorch_model.bin").stat().st_size == receipt["files"]["pytorch_model.bin"]["bytes"]
        self.upstream = hub.hf_wav2vec2_custom(str(path))
        self.normalize = normalize
        cfg = self.upstream.model.config
        assert cfg.model_type == "wav2vec2" and cfg.num_hidden_layers == 24
        assert cfg.hidden_size == 1024 and not cfg.add_adapter
        assert list(cfg.conv_stride) == [5, 2, 2, 2, 2, 2, 2]
        self._num_layers = cfg.num_hidden_layers + 1
        self._hidden_sizes = [cfg.hidden_size] * self._num_layers
        self._downsample_rates = [320] * self._num_layers
        self.upstream.eval()


class MmsFrontend(S3prlFrontend):
    """Same trained layer mixture and audited ceil-frame repair as frozen S3PRL."""

    def __init__(self, fs=16000, frontend_conf=None, download_dir=None,
                 multilayer_feature=True, layer=-1):
        AbsFrontend.__init__(self)
        assert fs in (16000, "16k") and multilayer_feature and layer == -1
        assert frontend_conf["upstream"] == "hf_wav2vec2_custom"
        assert frontend_conf.get("tile_factor", 1) == 1
        self.upstream = MetadataMmsUpstream(frontend_conf["path_or_url"],
                                            frontend_conf.get("normalize", False))
        self.upstream.eval()
        self.featurizer = Featurizer(self.upstream, layer_selections=None)
        self.multilayer_feature = True
        self.layer = -1
        self.frontend_type = "s3prl"
        self.hop_length = self.featurizer.downsample_rate
        self.tile_factor = 1


def load_mms_asr(config, device="cuda:0"):
    """Construct raw-SSL ASR. Caller separately restores any authorized full state.

    config['mms_asr_config'] is required. Optional token_list is a text-file path;
    otherwise the same frozen 2405-token list embedded in the ASR YAML is used.
    No model checkpoint from config is opened by this loader.
    """
    from espnet2.tasks.asr import ASRTask, frontend_choices
    from espnet2.torch_utils.initialize import initialize

    from probal_paths import load_asr_yaml
    cfg = load_asr_yaml(config["mms_asr_config"], config.get("randomness", {}).get("asr"))
    if config.get("token_list"):
        cfg["token_list"] = Path(config["token_list"]).read_text().splitlines()
    assert len(cfg["token_list"]) == config["vocabulary_size"]
    assert cfg["frontend"] == "stage10b_mms" and cfg["init"] is None
    frontend_choices.classes["stage10b_mms"] = MmsFrontend
    model = ASRTask.build_model(argparse.Namespace(**cfg))
    # Apply the inherited Xavier/bias/norm policy ONLY to newly constructed
    # non-SSL children. The feature mixture is separately initialized to zeros.
    # The SSL encoder never enters initialize(), unlike historical init+reload.
    downstream = torch.nn.ModuleDict({
        name: module for name, module in model.named_children() if name != "frontend"
    })
    initialize(downstream, "xavier_uniform")
    with torch.no_grad():
        model.frontend.featurizer.weights.zero_()
    assert all(p.requires_grad and p.dtype == torch.float32 for p in model.parameters())
    model.frontend.upstream.upstream.model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    return model.to(device), cfg["token_list"]
