import numpy as np
G=np.array([-.25,-.5,.75,-.5,1.,-.5])
S=dict(zip('air_height_mean air_height_sd contact_height_sd flat_pitch_sd other_pitch_mean other_pitch_sd stick_speed_sd slide_speed_sd free_speed_sd'.split(),[.1,.08,.025,.1,-.4,.3,.05,.2,.5]))
def feet():
 a=np.array([[0,.1,0],[.01,.1,0],[.03,.12,.01]]); b=a+np.array([[.2,0,0],[.2,0,0],[.16,.04,.08]]); return a,b
