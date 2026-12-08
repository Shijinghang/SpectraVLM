import numpy as np

def regression(pairs):
    total=len(pairs);valid=[(t,p) for t,p in pairs if p is not None]
    result={'eligible':total,'valid':len(valid),'missing':total-len(valid),'coverage':len(valid)/total if total else None}
    if valid:
        t,p=np.asarray(valid).T;err=p-t;norm=err/(1+t);delta=np.abs(norm);ss=np.sum((t-t.mean())**2)
        result.update(mae=float(np.mean(np.abs(err))),mse=float(np.mean(err**2)),rmse=float(np.sqrt(np.mean(err**2))),
                      r2=float(1-np.sum(err**2)/ss) if len(t)>1 and ss>0 else None,
                      nmad=float(1.4826*np.median(np.abs(norm-np.median(norm)))),
                      median_abs_normalized_error=float(np.median(delta)))
    else:result.update(mae=None,mse=None,rmse=None,r2=None,nmad=None,median_abs_normalized_error=None);delta=np.array([])
    for limit in (.003,.01,.05,.15):
        success=int(np.sum(delta<=limit));result[f'success_abs_dz_le_{limit}_all']=success/total if total else None
        result[f'failure_abs_dz_gt_{limit}_or_missing_all']=(total-success)/total if total else None
    return result
