"""Exact extracted Stage08 scoring/aggregate functions; no score semantics change.\nSource SHA256: d1ec093b634291810ecc18109b47c82734a9188dc4ed37e86b00d9fa617e811a"""
from functools import lru_cache
import jiwer,unicodedata
PROFILES={"E0":"LEGACY_CS","E1":"UNICODE_CASEFOLD","E2":"CTCDRO_NATIVE_PINNED","E3":"CTCDRO_CASE_CONTROL"}

@lru_cache(maxsize=200000)
def unit(ref,hyp):
    a=jiwer.process_characters(ref,hyp)
    return len(ref),a.substitutions,a.insertions,a.deletions

def scored_row(r,profile):
    ref=r.get('reference_scoring');hyp=r.get('hypothesis_scoring')
    if not isinstance(ref,str) or not isinstance(hyp,str):raise ValueError('Frozen E0 scoring text missing')
    if profile=='E1':ref=unicodedata.normalize('NFC',ref.casefold());hyp=unicodedata.normalize('NFC',hyp.casefold())
    if profile=='E0' and all(k in r for k in ['reference_chars','substitutions','insertions','deletions']):
        n,s,i,d=[int(r[k]) for k in ['reference_chars','substitutions','insertions','deletions']]
        if n!=len(ref) or s+i+d!=int(r['edits']):raise ValueError('Inconsistent original integer counts')
    else:n,s,i,d=unit(ref,hyp)
    return dict(utt_id=r['utt_id'],group_id=r['group_id'],raw_reference=r.get('reference'),raw_hypothesis=r.get('hypothesis'),
        reference_scoring=ref,hypothesis_scoring=hyp,reference_tokens=list(ref),hypothesis_tokens=list(hyp),N=n,S=s,I=i,D=d,E=s+i+d,
        duration=r.get('duration',0),lid_reference=r.get('lid_reference'),lid_hypothesis=r.get('lid_hypothesis'),lid_correct=r.get('lid_correct'),status='COMPLETE')

def aggregate(a,profile,out):
    groups=[]
    for g in sorted({r['group_id'] for r in out}):
        rs=[r for r in out if r['group_id']==g];count={k:sum(int(r[k]) for r in rs) for k in ['N','S','I','D','E']}
        z={**a,'score_profile':profile,'scorer_version':'stage08_'+PROFILES[profile]+'_v1','group_id':g,**count,
           'cer':100*count['E']/count['N'] if count['N'] else None,'utterances':len(rs),'audio_seconds':sum(float(r.get('duration') or 0) for r in rs)}
        lids=[r['lid_correct'] for r in rs if r.get('lid_correct') is not None]
        z['lid_accuracy']=100*sum(x in (True,1,'True','true') for x in lids)/len(lids) if lids else None
        groups.append(z)
    valid=all(g['cer'] is not None for g in groups)
    h=[g['cer'] for g in groups if g['group_id'].split('_')[0] in ['nan','cmn','ron']]
    rr=[g['cer'] for g in groups if g['group_id'].split('_')[0] in ['ces','pol','spa']]
    run={**a,'score_profile':profile,'scorer_version':'stage08_'+PROFILES[profile]+'_v1',
         'N':sum(g['N'] for g in groups),'S':sum(g['S'] for g in groups),'I':sum(g['I'] for g in groups),'D':sum(g['D'] for g in groups),
         'E':sum(g['E'] for g in groups),'groups':len(groups),'utterances':len(out),
         'macro_cer':sum(g['cer'] for g in groups)/len(groups) if valid else None,
         'worst_cer':max(g['cer'] for g in groups) if valid else None,
         'worst_group':max(groups,key=lambda x:x['cer'])['group_id'] if valid else None,
         'H_cer':sum(h)/len(h) if len(h)==3 and 'set5' not in a['protocol_id'] else None,
         'R_cer':sum(rr)/len(rr) if len(rr)==3 and 'set5' not in a['protocol_id'] else None}
    return groups,run
