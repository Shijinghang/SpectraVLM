"""Strict JSON target extraction; never infer targets from explanation text."""
import json
import math
import re


def parse(text,require_explanation=True,output_schema=None):
    schema_mode=output_schema or ('evidence_reason' if require_explanation else 'direct')
    if schema_mode not in ('direct','evidence','evidence_reason'):
        raise ValueError('Unknown output schema: '+schema_mode)
    needs_evidence=schema_mode!='direct'
    needs_reason=schema_mode=='evidence_reason'
    def reject_constant(value):
        raise ValueError('Nonstandard JSON constant: '+value)
    def unique(pairs):
        out={}
        for k,v in pairs:
            if k in out:raise ValueError('Duplicate JSON key')
            out[k]=v
        return out
    text=text.strip()
    fenced=re.fullmatch(r'```(?:json)?\s*\n?(.*?)\n?```',text,re.S|re.I)
    if fenced:text=fenced[1].strip()
    try:
        obj=json.loads(text,object_pairs_hook=unique,parse_constant=reject_constant)
        if not isinstance(obj,dict):raise ValueError('Not an object')
    except (ValueError,TypeError):
        return {'class':None,'redshift':None,'json_valid':False,'schema_valid':False}
    cls=obj.get('class');cls=cls if cls in ('STAR','GALAXY','QSO') else None
    z=obj.get('redshift')
    numeric=type(z) in (int,float) and math.isfinite(z) and z>=0
    evidence=obj.get('evidence')
    expected={'class','redshift'}
    if needs_evidence:expected.add('evidence')
    if needs_reason:expected.add('reason')
    schema=(set(obj)==expected and cls is not None
            and ((cls=='STAR' and z is None) or (cls!='STAR' and numeric))
            and (not needs_evidence or isinstance(evidence,list))
            and (not needs_reason or isinstance(obj.get('reason'),str)))
    if schema and needs_evidence:
        for e in evidence:
            if not isinstance(e,dict) or set(e)!={'feature','observed_wavelength_angstrom','line_identification'}:
                schema=False;break
            w=e['observed_wavelength_angstrom'];line=e['line_identification']
            if not (isinstance(e['feature'],str) and (line is None or isinstance(line,str))
                    and (w is None or (type(w) in (int,float) and math.isfinite(w) and w>0))):
                schema=False;break
    return {'class':cls,'redshift':float(z) if numeric else None,
            'json_valid':True,'schema_valid':bool(schema)}
