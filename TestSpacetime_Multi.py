import numpy as np
from spacetime_minkowski import SpaceTime_Minkowski
from spacetime_schwarschild import SpaceTime_Schwarschild
from spacetime_kerr import SpaceTime_Kerr
import matplotlib.pyplot as plt
from integrator_gausslegendre import Integrator_GaussLegendre
import sys

r2o2 = np.sqrt(2)/2

inits = []
inits.append({"x":50,"y":0,"z":0,"hasMass":True, \
             "v_x":-0.5,"v_y":0,"v_z":0,"h":0.1})

inits.append({"x":-25,"y":0,"z":0,"hasMass":True, \
             "v_x":0,"v_y":0,"v_z":0,"h":0.1})
inits.append({"x":-25,"y":25,"z":0,"hasMass":True, \
             "v_x":0,"v_y":0,"v_z":0,"h":0.1})
inits.append({"x":-25,"y":50,"z":0,"hasMass":True, \
             "v_x":0,"v_y":0,"v_z":0,"h":0.1})

inits.append({"x":0,"y":0,"z":0,"hasMass":True, \
             "v_x":0,"v_y":0,"v_z":0,"h":0.1})
inits.append({"x":0,"y":25,"z":0,"hasMass":True, \
             "v_x":0,"v_y":0,"v_z":0,"h":0.1})
inits.append({"x":0,"y":50,"z":0,"hasMass":True, \
             "v_x":0,"v_y":0,"v_z":0,"h":0.1})

inits.append({"x":25,"y":0,"z":0,"hasMass":True, \
             "v_x":0,"v_y":0,"v_z":0,"h":0.1})
inits.append({"x":25,"y":25,"z":0,"hasMass":True, \
             "v_x":0,"v_y":0,"v_z":0,"h":0.1})
inits.append({"x":25,"y":50,"z":0,"hasMass":True, \
             "v_x":0,"v_y":0,"v_z":0,"h":0.1})

inits.append({"x":50,"y":0,"z":0,"hasMass":True, \
             "v_x":0,"v_y":0,"v_z":0,"h":0.1})
inits.append({"x":50,"y":25,"z":0,"hasMass":True, \
             "v_x":0,"v_y":0,"v_z":0,"h":0.1})
inits.append({"x":50,"y":50,"z":0,"hasMass":True, \
             "v_x":0,"v_y":0,"v_z":0,"h":0.1})

inits.append({"x":75,"y":0,"z":0,"hasMass":True, \
             "v_x":0,"v_y":0,"v_z":0,"h":0.1})
inits.append({"x":75,"y":25,"z":0,"hasMass":True, \
             "v_x":0,"v_y":0,"v_z":0,"h":0.1})
inits.append({"x":75,"y":50,"z":0,"hasMass":True, \
             "v_x":0,"v_y":0,"v_z":0,"h":0.1})

fig, (ax1,ax2) = plt.subplots(nrows=1, ncols=2, sharex=True)
ax1.set_aspect('equal')
ax1.grid(True)
ax1.set_xlim(-101,101)
ax1.set_ylim(-101,101)
ax2.set_aspect('equal')
ax2.grid(True)
ax2.set_xlim(-101,101)
ax2.set_ylim(-101,101)

figSize = fig.get_size_inches()
fig.set_size_inches( [1.5*figSize[0],figSize[1]] )

plt.show(block=False)
plt.ion()
 
metric = "Kerr"
handles = []
st_temp = eval("SpaceTime_"+metric+"()")
for iobject,init in enumerate(inits):
   st_temp.x_states = np.nan # re-init temporary metric
   x = init["x"]
   y = init["y"]
   z = init["z"]
   v_x = init["v_x"]
   v_y = init["v_y"]
   v_z = init["v_z"]
   hasMass = init["hasMass"]
   h = init["h"]
   v_mag = np.sqrt( v_x**2 + v_y**2 + v_z**2 )
   x_temp = st_temp.CartesianToStates( 0, v_x, v_y, v_z, \
                                       0, x, y, z )
   v_t, v_r, v_theta, v_phi, \
      t, r, theta, phi = st_temp.StatesToVariables( x_temp )
   delta = 1
   for icount in range(1000):
      v_t = np.nan
      X = st_temp.VariablesToStates( v_t, v_r, v_theta, v_phi, \
                                     t, r, theta, phi, hasMass )
      if not hasMass:
         v_achieved = v_mag
         break
      v_t,v_x,v_y,v_z,t,x,y,z = \
         st_temp.StatesToCartesian( X )
      v_achieved = np.sqrt( v_x**2 + v_y**2 + v_z**2 ) / v_t    
      if v_achieved < v_mag:
         scl = 1 + delta
      else:
         scl = 1 - delta
      v_r *= scl
      v_theta *= scl
      v_phi *= scl
      delta *= 0.9
   print("v_achieved",v_achieved)
   lineInertial, = ax1.plot( [], [], linewidth=1, marker='.' )
   line, = ax2.plot( [], [], linestyle=None, marker='o' )
   handles.append( {"metric":eval("SpaceTime_"+metric+"()"), \
                    "integrator":Integrator_GaussLegendre(), \
                    "states":np.nan, "worldline":[], \
                    "lineInertial":lineInertial, \
                    "line":line} )
   handles[-1]["metric"].hasMass = hasMass
   handles[-1]["metric"].x_states = X.copy()
   handles[-1]["metric"].name = "object%2d"%iobject
   handles[-1]["integrator"].DefineF( handles[-1]["metric"].F )
   handles[-1]["integrator"].SetX( handles[-1]["metric"].x_states )
   handles[-1]["integrator"].SetDt( h )
   vt,vx,vy,vz,t,x,y,z = handles[-1]["metric"].StatesToCartesian()
   handles[-1]["worldline"].append( [vt,vx,vy,vz,t,x,y,z] )

r_s = np.nan
if 'r_s' in dir(handles[-1]["metric"]):
   r_s = handles[-1]["metric"].r_s
   x_r_s = []
   y_r_s = []
   for ang in range(0,361):
      x_r_s.append( r_s*np.cos(np.deg2rad(ang)))
      y_r_s.append( r_s*np.sin(np.deg2rad(ang)))
   ax1.plot( x_r_s, y_r_s )   

dt = 0.1
for iLoop in range(1001):

   time = dt*iLoop

##   if iLoop%10==0:
##      print("%9.2f"%time,end="")
   
   for iobject,handle in enumerate( handles ):

      if r_s==r_s:
         if handle["metric"].x_states[5] <= r_s:
            continue
      
      numLoop = 0
      while handle["metric"].x_states[4] < time:
         handle["integrator"].Step()
         handle["metric"].NormalizeVelocity()
         numLoop += 1
      v_t,v_x,v_y,v_z,t,x,y,z = handle["metric"].StatesToCartesian()
      if t > handle["worldline"][-1][4]:
         handle["worldline"].append( [v_t,v_x,v_y,v_z,t,x,y,z] )
      if np.sqrt(vx**2+vy**2+v_z**2)>1000:
         print(v_t,v_x,v_y,v_z)
         breakpoint()

      if iLoop%10==0:
##         print(">T%9.2f<>X%9.2f<>Y%9.2f<>N%2d<"%(t,x,y,numLoop),end="")
         if iobject==0:
            xData = handle["lineInertial"].get_xdata()
            yData = handle["lineInertial"].get_ydata()
            worldline = np.array( handle["worldline"] )
            xData0 = np.append( xData, np.interp( time, worldline[:,4], worldline[:,5] ) )
            yData0 = np.append( yData, np.interp( time, worldline[:,4], worldline[:,6] ) )
         worldline = np.array( handle["worldline"] )
         
##         xData = handle["lineInertial"].get_xdata()
##         yData = handle["lineInertial"].get_ydata()
##         xData = np.append( xData, np.interp( time, worldline[:,4], worldline[:,5] ) )
##         yData = np.append( yData, np.interp( time, worldline[:,4], worldline[:,6] ) )

         handle["lineInertial"].set_data( worldline[:,5], worldline[:,6] )
         
##         xData -= xData0
##         yData -= yData0
         
         tPos = handles[0]["metric"].LorentzTransform( worldline )
         observedPos = handles[0]["metric"].ObservedPoint( tPos )
         #if not np.isnan(observedPos).any():
         handle["line"].set_data( [observedPos[1]], [observedPos[2]] )
         #else:
         #   handle["line"].set_data( [], [] )
         
   if iLoop%10==0:
##      print("")
      plt.pause(0.01)
