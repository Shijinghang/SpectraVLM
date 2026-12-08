import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"code/spectral_llm"))
from spectral_llm.evaluation.answers import parse
from spectral_llm.evaluation.metrics import regression

@pytest.mark.parametrize("text", [
    '{"class":"STAR","class":"QSO","redshift":1.0}',
    '{"class":"QSO","redshift":NaN}',
    'The answer is {"class":"QSO","redshift":1.0}',
])
def test_no_target_recovery_from_invalid_json(text):
    p=parse(text,False)
    assert p["class"] is None and not p["json_valid"]

def test_direct_and_explanation_schemas_distinct():
    text='{"class":"QSO","redshift":1.2}'
    assert parse(text,False)["schema_valid"]
    assert not parse(text,True)["schema_valid"]
    assert not parse('{"class":"QSO","redshift":true}',False)["schema_valid"]

def test_missing_redshift_stays_in_success_denominator():
    r=regression([(1.,1.),(2.,None)])
    assert r["coverage"]==.5 and r["mse"]==0
    assert r["success_abs_dz_le_0.003_all"]==.5
    assert r["r2"] is None

def test_final_label_eligibility_matches_explicit_original_format():
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
    from score import redshift_eligible
    assert not redshift_eligible({'class':'STAR','redshift':None})
    assert redshift_eligible({'class':'GALAXY','redshift':.2})
    assert redshift_eligible({'class':'QSO','redshift':6.5})
    assert not redshift_eligible({'class':'QSO','redshift':None,'redshift_eligible':False})
    with pytest.raises(AssertionError):redshift_eligible({'class':'QSO','redshift':None})
