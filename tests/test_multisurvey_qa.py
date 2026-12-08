import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from multisurvey.qa import Teacher, strict_json, validate_answer
import threading


def item(mode='spectrum'):
    obs={'photometry':[{'id':'WISE.W1.forced','source':'photometry','band':'W1','magnitude':18.,'extinction_state':'observed'},
                       {'id':'WISE.W2.forced','source':'photometry','band':'W2','magnitude':18.61,'extinction_state':'observed'}], 'astrometry':[]}
    return {'targets':{'class':'QSO','redshift':1.},'origin':'new',
            'row':{'input_modality':mode},'observation':obs if mode=='catalog_only' else None,
            'visual':{'coverage_angstrom':[3600,9000]}}


def answer(reason):return {'class':'QSO','redshift':1.,'evidence':[],'reason':reason}


def test_duplicate_json_and_nan_rejected():
    with pytest.raises(ValueError):strict_json('{"a":1,"a":2}')
    with pytest.raises(ValueError):strict_json('{"a":NaN}')


def test_formula_wrong_arithmetic_rejected():
    with pytest.raises(AssertionError,match='arithmetic'):
        validate_answer(answer('The expected position is 1549.06 * (1 + 1.0) = 5000.00 Angstrom.'),item())


def test_invented_catalog_spectral_evidence_rejected():
    a=answer('The broad optical emission supports a quasar interpretation.')
    a['evidence']=[{'source':'spectrum','measurements':[],'feature':'Broad line',
                    'observed_wavelength_angstrom':5000,'line_identification':'C IV'}]
    with pytest.raises(AssertionError):validate_answer(a,item('catalog_only'))


def test_wrong_wise_direction_and_color_rejected():
    with pytest.raises(AssertionError,match='direction'):
        validate_answer(answer('W2 is brighter than W1, consistent with this classification.'),item('catalog_only'))
    with pytest.raises(AssertionError,match='color'):
        validate_answer(answer('W1-W2 = 0.61, which is consistent with this classification.'),item('catalog_only'))


def test_cautious_catalog_answer_allowed():
    validate_answer(answer('W1-W2 = -0.61 in AB. These colors alone do not uniquely determine the class.'),item('catalog_only'))


def test_json_numeric_redshift_does_not_require_decimal_spelling():
    a=answer('The plot is compatible with a quasar, with uncertain line identifications.')
    a['redshift']=1
    validate_answer(a,item())
    a['redshift']=True
    with pytest.raises(AssertionError):validate_answer(a,item())


def test_api_sessions_reuse_connections_and_isolate_threads_and_providers():
    teacher=Teacher.__new__(Teacher)
    teacher.http=threading.local()
    teacher.providers=[{'trust_env':False},{}]
    primary=teacher.http_session(0)
    assert primary is teacher.http_session(0)
    assert not primary.trust_env
    assert teacher.http_session(1).trust_env
    assert primary is not teacher.http_session(1)
    other=[]
    thread=threading.Thread(target=lambda:other.append(teacher.http_session(0)))
    thread.start();thread.join()
    assert other[0] is not primary
