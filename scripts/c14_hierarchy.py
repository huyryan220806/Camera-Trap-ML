"""Factor the species posterior into a coarse group and within-group decisions."""
import numpy as np
from scipy.special import logsumexp, softmax
from c08_gap import ParentMetrics

GROUPS=((0,2,3,7),(4,5),(1,),(6,))
GROUP_OF=np.array([next(i for i,g in enumerate(GROUPS) if c in g) for c in range(8)])


def features(z):
    group=np.stack([logsumexp(z[:,:,list(g)],axis=2) for g in GROUPS],axis=2)
    return (group,z[:,:,list(GROUPS[0])],z[:,:,list(GROUPS[1])])


def scores(tasks,coef):
    post=[softmax(np.einsum("nbc,b->nc",x,theta[:3])+theta[3:3+x.shape[2]],axis=1)
          for x,theta in zip(tasks,coef,strict=True)]
    p=np.empty((len(tasks[0]),8))
    for j,g in enumerate(GROUPS):
        conditional=post[j+1] if len(g)>1 else 1
        p[:,list(g)]=post[0][:,j,None]*conditional
    return p


def predict(z,coef):
    return np.mean([scores(features(x),theta) for x,theta in zip(z,coef,strict=True)],axis=0)


def learn(folds,rows):
    train,held=[],[]
    for x,y,w,idx,outside in folds:
        w=w/np.bincount(y,weights=w,minlength=8)[y]
        task=[]
        for j,values in enumerate(features(x)):
            mask=np.ones(len(y),dtype=bool) if j==0 else GROUP_OF[y]==j-1
            lut=GROUP_OF if j==0 else np.array([GROUPS[j-1].index(c) if c in GROUPS[j-1] else -1 for c in range(8)])
            task.append((values[mask],lut[y[mask]],w[mask]/w[mask].sum()))
        train.append(task)
        held.append((idx,features(outside)))
    coef=np.zeros((len(folds),3,7))
    coef[:,:,:3]=1/3
    first,second=np.zeros_like(coef),np.zeros_like(coef)
    metrics=ParentMetrics(rows)
    held_p=np.empty((len(rows),8))
    states,history=[],[]
    best,chosen=np.inf,0
    for epoch in range(1,61):
        for k,tasks in enumerate(train):
            for j,(x,y,w) in enumerate(tasks):
                nclass=x.shape[2]
                theta=coef[k,j]
                z=np.einsum("nbc,b->nc",x,theta[:3])+theta[3:3+nclass]
                diff=softmax(z,axis=1)
                diff[np.arange(len(y)),y]-=1
                diff*=w[:,None]
                grad=np.zeros(7)
                grad[:3]=np.einsum("nbc,nc->b",x,diff)+.12*(theta[:3]-1/3)
                grad[3:3+nclass]=diff.sum(0)+.25*theta[3:3+nclass]
                first[k,j]=.9*first[k,j]+.1*grad
                second[k,j]=.999*second[k,j]+.001*grad**2
                theta-=.025*(first[k,j]/(1-.9**epoch))/(np.sqrt(second[k,j]/(1-.999**epoch))+1e-8)
                theta[:3]=np.maximum(0,theta[:3])
            idx,outside=held[k]
            held_p[idx]=scores(outside,coef[k])
        oof=metrics.get(held_p)[0]
        value=oof["image_balanced_crop_ce"]+1-oof["macro_f1"]
        if value<best-.0005:
            best,chosen=value,epoch
        history.append(dict(epoch=epoch,oof=oof,monitor=value,wait=epoch-chosen))
        states.append(coef.copy())
        if epoch-chosen>=8: break
    return chosen,states,history
