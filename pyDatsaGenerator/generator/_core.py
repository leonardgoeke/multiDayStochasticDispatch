"""Experimental continuous daily joint realization / forecast generator.

M1: seasonal dynamic factors + persistent advected forecast residual state.
M2: same process with semi-Markov circulation states, conditional drift/covariance.
No forecast calibration; the historical target is the frozen EC46-like distribution.
"""
from pathlib import Path
import json,calendar
import numpy as np
import pandas as pd

COUNTRIES=np.array(['DE','FR','CH']);VARIABLES=np.array(['demand_mw','onshore_wind_cf','solar_pv_cf'])

def calendar_features(dates):
 d=pd.DatetimeIndex(dates);day=d.day_of_year.to_numpy();day=day-(d.is_leap_year&(day>=60)).astype(int);ang=2*np.pi*(day-1)/365
 basis=np.column_stack([np.ones(len(d))]+[f(k*ang) for k in range(1,5) for f in (np.sin,np.cos)])
 phase=(day-1)%7;weekly=np.eye(7)[phase][:,:6];return basis,weekly

def seasons(dates):
 m=pd.DatetimeIndex(dates).month.to_numpy();return np.where(np.isin(m,[12,1,2]),0,np.where(np.isin(m,[3,4,5]),1,np.where(np.isin(m,[6,7,8]),2,3)))

def to_latent(y,eps=1e-4):
 x=np.asarray(y,dtype=float).copy();x[...,0::3]=np.log(x[...,0::3]);v=np.clip(x[...,1::3],eps,1-eps);x[...,1::3]=np.log(v)-np.log1p(-v);v=np.clip(x[...,2::3],eps,1-eps);x[...,2::3]=np.log(v)-np.log1p(-v);return x

def from_latent(z):
 from scipy.special import expit
 y=np.asarray(z).copy();y[...,0::3]=np.exp(y[...,0::3]);y[...,1::3]=expit(y[...,1::3]);y[...,2::3]=expit(y[...,2::3]);return y

def nearest_pd(c,shrink=.1):
 c=np.asarray(c);c=(c+c.T)/2;c=(1-shrink)*c+shrink*np.diag(np.diag(c));val,vec=np.linalg.eigh(c);floor=max(float(np.max(val))*1e-7,1e-9);return (vec*np.maximum(val,floor))@vec.T

def condition_design(x,dates,regimes=None):
 b,_=calendar_features(dates);parts=[np.asarray(x),b[:,:5]]
 if regimes is not None:parts.append(np.eye(5)[np.asarray(regimes,dtype=int)])
 return np.concatenate(parts,axis=-1)

class JointEC46Generator:
 """Read-only fitted artifacts. Each generate() call owns an independent stream.

 Output units: demand MW; onshore wind and solar CF, not generation MW.
 Forecast shape [issue,10,lead,country,variable]; lead starts at one day.
 Member identifiers are coherent within an issue, not persistent physical identities
 across separate issues. M2 regime codes 0..4 map to [-1,0,1,2,3] ERA5 codes.
 """
 def __init__(self,config,arrays):self.config=config;self.a=arrays
 @classmethod
 def load(cls,model_dir):
  p=Path(model_dir);cfg=json.loads((p/'model.json').read_text())
  with np.load(p/'parameters.npz',allow_pickle=False) as z:a={k:z[k] for k in z.files}
  return cls(cfg,a)
 def _climatology(self,dates):
  b,w=calendar_features(dates);x=np.c_[b,w]@self.a['calendar_beta'];return x
 def _standardize(self,y,dates):return (to_latent(y,self.config['epsilon'])-self._climatology(dates))/self.a['scale']
 def generate(self,years=80,seed=42,forecast_horizon=34,issue_interval_days=2,chunk_days=90,*,start_date='2030-01-01',days=None,issue_offsets=None):
  """Yield bounded-memory, chunk-size-invariant synthetic data; never precompute years.

  `days` / `issue_offsets` support small pilot experiments. Production example:
  for chunk in generator.generate(years=80, seed=42): process(chunk)
  This does NOT imply this experimental artifact has passed scientific validation.
  """
  if forecast_horizon<1 or forecast_horizon>self.config['horizon']:raise ValueError('horizon must be 1..34')
  if chunk_days<1 or issue_interval_days<1:raise ValueError('positive chunk and issuance intervals required')
  start=pd.Timestamp(start_date).normalize();total=int(days) if days is not None else int(((start+pd.DateOffset(years=int(years)))-start).days)
  if total<1:raise ValueError('positive generation length required')
  H=self.config['horizon'];K=self.config['factors'];M=10;mode=self.config['model'];A=self.a
  sseq=np.random.SeedSequence(seed);arng,frng,rrng=[np.random.default_rng(s) for s in sseq.spawn(3)]
  wind=np.zeros(3);wr=np.random.default_rng([seed,719]);low=False;leftwind=0;slow=np.zeros(4);extra=np.random.default_rng(sseq.spawn(1)[0]);state1=np.zeros(K);state2=np.zeros(K);idio=np.zeros(9);regime=0;remaining=0
  def new_regime(date,initial=False):
   nonlocal regime,remaining
   season=int(seasons([date])[0]);p=A['regime_frequency'][season] if initial else A['regime_transition'][season,regime]
   regime=int(rrng.choice(5,p=p));remaining=int(rrng.choice(np.arange(1,A['duration_probability'].shape[-1]+1),p=A['duration_probability'][season,regime]))
  def step(date):
   nonlocal low,leftwind,state1,state2,idio,remaining
   sea=int(seasons([date])[0])
   if mode=='M2':
    if remaining<=0:new_regime(date,initial=False)
    group=sea*5+regime;remaining-=1
   else:group=sea
   innovation=A['actual_cholesky'][group]@arng.standard_normal(K+9)+A['actual_drift'][group]
   f=A['factor_ar1']@state1+A['factor_ar2']@state2+innovation[:K];idio=A['idio_phi']*idio+innovation[K:];state2=state1;state1=f
   x=A['loadings']@f+idio
   if 'slow_phi' in A:
    shock=(A['loadings']@innovation[:K]+innovation[K:])[A['renew']]
    slow[:]=slow*A['slow_phi']+A['slow_beta'][sea]@np.r_[1,shock]+A['slow_L'][sea]@extra.standard_normal(4)
    x[::3]=slow[0]*A['slow_loading']+slow[1:]
   if 'wind_phi' in A:
    shock=(A['loadings']@innovation[:K]+innovation[K:])[1::3]
    wind[:]=wind*A['wind_phi']+A['bridge'][sea]@(shock-A['wmean'][sea])+A['drift_w'][sea]
    value=wind.copy()
    if mode=='W2':
     from scipy.special import ndtr
     if leftwind==0:
      low=not low
      leftwind=int(wr.choice(A['duration'].shape[1],p=A['duration'][int(low)]))
     leftwind-=1
     value[0]=np.interp(ndtr(wind[0]),A['grid'],A['conditional'][int(low)])
    x[1::3]=A['wind_basis']@value
   return x,regime
  new_regime(start-pd.Timedelta(days=self.config['burn_in_days']),True)
  for t in range(-self.config['burn_in_days'],0):step(start+pd.Timedelta(days=t))
  truth={};latest=-1;u=None;previous_issue=None
  def ensure(end):
   nonlocal latest
   for t in range(latest+1,end+1):
    date=start+pd.Timedelta(days=t);x,r=step(date);y=from_latent(self._climatology([date])[0]+A['scale']*x);truth[t]=(x,y,r)
   latest=max(latest,end)
  custom=None if issue_offsets is None else np.asarray(issue_offsets,dtype=int)
  if custom is not None and (np.any(custom<0) or np.any(custom>=total) or np.any(np.diff(custom)<=0)):raise ValueError('issue offsets must be sorted unique days inside episode')
  for left in range(0,total,chunk_days):
   right=min(total,left+chunk_days);ensure(right-1+H)
   issues=np.arange(left,right);issues=issues[issues%issue_interval_days==0] if custom is None else custom[(custom>=left)&(custom<right)]
   fore=[];verification=[];valid=[]
   for t in issues:
    issue=start+pd.Timedelta(days=int(t));sea=int(seasons([issue])[0]);r=truth[int(t)][2];group=sea*5+r if mode=='M2' else sea
    x=np.array([truth[int(t+h)][0] for h in range(1,H+1)]);r_future=np.array([truth[int(t+h)][2] for h in range(1,H+1)]);vd=pd.date_range(issue+pd.Timedelta(days=1),periods=H,freq='D')
    design=condition_design(x,vd,r_future if mode=='M2' else None);conditional=np.einsum('hd,hdj->hj',design,A['forecast_coefficients'])
    if previous_issue is None:u=(A['u_initial_mean'][group]+A['u_initial_cholesky'][group]@frng.standard_normal(H*9)).reshape(H,9)
    else:
     gap=int(t-previous_issue);transport=np.zeros((H,9))
     if gap<H:transport[:H-gap]=(A['revision_rho'][:H-gap]**(gap/2))*u[gap:]
     # Covariance trained on two-day transitions; other gaps use variance-growth scaling.
     innovation=(A['u_innovation_cholesky'][group]@frng.standard_normal(H*9)).reshape(H,9)
     if gap!=2:
      rho=A['revision_rho'];variance=np.sum(A['u_initial_cholesky'][group]**2,axis=1).reshape(H,9);wanted=variance.copy()
      if gap<H:wanted[:H-gap]-=rho[:H-gap]**gap*variance[gap:]
      fitted=np.sum(A['u_innovation_cholesky'][group]**2,axis=1).reshape(H,9);innovation*=np.sqrt(np.maximum(wanted,1e-8)/np.maximum(fitted,1e-8))
     u=transport+innovation+A['u_innovation_mean'][group].reshape(H,9)
    d=(frng.standard_normal((M,H*9))@A['member_cholesky'][group].T).reshape(M,H,9);d=(d-d.mean(0))*np.sqrt(M/(M-1))
    z=x[None]+conditional[None]+u[None]+d
    forecast=from_latent(self._climatology(vd)[None]+z*A['scale'])
    fore.append(forecast[:,:forecast_horizon].reshape(M,forecast_horizon,3,3));verification.append(np.array([truth[int(t+h)][1] for h in range(1,forecast_horizon+1)]).reshape(forecast_horizon,3,3));valid.append(vd.values[:forecast_horizon]);previous_issue=int(t)
   actual=np.array([truth[t][1] for t in range(left,right)]).reshape(right-left,3,3);regs=np.array([truth[t][2] for t in range(left,right)],dtype=np.int8)
   yield dict(time=pd.date_range(start+pd.Timedelta(days=left),periods=right-left).values.astype('datetime64[ns]'),actual=actual,init_time=(start+pd.to_timedelta(issues,unit='D')).values.astype('datetime64[ns]'),valid_time=np.array(valid,dtype='datetime64[ns]').reshape(len(issues),forecast_horizon),forecast=np.array(fore,dtype=float).reshape(len(issues),M,forecast_horizon,3,3),forecast_actual=np.array(verification,dtype=float).reshape(len(issues),forecast_horizon,3,3),member=np.arange(1,11),country=COUNTRIES.copy(),variable=VARIABLES.copy(),regime=regs if mode=='M2' else np.full(len(regs),-99,dtype=np.int8),model=mode)
   for t in list(truth):
    if t<right:del truth[t]
