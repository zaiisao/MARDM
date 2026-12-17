import json
import numpy as np
from oracles.reference import obs
from fixtures.synthetic import G,S,feet

def test_q_report():
 a,b=feet(); a=a[:2]; b=b[:2]; result={}
 for name,factor in [('planted',0),('attenuated',.95),('slipping',1)]:
  aa=a.copy(); bb=b.copy(); aa[1]=aa[0]+factor*(aa[1]-aa[0]); bb[1]=bb[0]+factor*(bb[1]-bb[0]); n,e,*_=obs(aa,bb,G,S); result[name]={'stick_velocity_nll':float(-e[0,1,1]),'slide_velocity_nll':float(-e[0,2,2])}
 print(json.dumps({'class':'Q','source':'independent oracle only','results':result}))
