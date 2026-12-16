from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score


def evaluate(y, scores, cutoff):
    tn, fp, fn, tp = map(int, confusion_matrix(y, scores >= cutoff, labels=[0, 1]).ravel())
    auc = float(roc_auc_score(y, scores))
    return dict(auc=auc, ap=float(average_precision_score(y, scores)), gini=2*auc-1,
                recall=tp/(tp+fn), precision=tp/max(tp+fp, 1), tn=tn, fp=fp, fn=fn, tp=tp)
