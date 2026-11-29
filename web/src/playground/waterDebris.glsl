uniform vec4 uFloodOrigin; // base and world units per metre
uniform vec4 uFloodPose; // sin/cos asset tilt, half-depth in metres, solver time
uniform highp sampler2D uFloodRelease;
vec4 floodTurn;
vec3 floodWorld(vec3 p,float s) {
    return vec3(p.x,uFloodPose.y*p.y-s*p.z,s*p.y+uFloodPose.y*p.z);
}
float floodHash(vec3 p) {
    p=fract(p*.1031); p+=dot(p,p.yzx+33.33);
    return fract((p.x+p.y)*p.z);
}
void modifySplatCenter(inout vec3 center) {
    floodTurn = vec4(0.,0.,0.,1.);
    vec3 p=(floodWorld(center,uFloodPose.x)-uFloodOrigin.xyz)/uFloodOrigin.w;
    if(p.z<.06 || p.z>6.) return;
    // Jittered 3-D Voronoi fragments. Every splat with the same nearest seed
    // gets one release time, pivot and rigid trajectory.
    vec3 spacing=vec3(1.45,1.28,.85);
    vec3 lattice=p/spacing;
    vec3 cell=floor(lattice);
    float nearest=1e6;
    vec3 pivot=vec3(0), key=cell;
    for (int z=-1;z<=1;++z) for(int y=-1;y<=1;++y) for(int x=-1;x<=1;++x) {
        vec3 k=cell+vec3(x,y,z);
        vec3 seed=k+.2+.6*vec3(floodHash(k+12.),floodHash(k-7.),floodHash(k+42.));
        float d=dot(seed-lattice,seed-lattice);
        if(d<nearest){nearest=d;pivot=seed*spacing;key=k;}
    }
    if(pivot.z<.12 || pivot.z>=5.4) return;
    int row=int(clamp(floor((.5+.5*pivot.y/uFloodPose.z)*16.),0.,15.));
    int band=int(floor(pivot.z/.45));
    float rand=floodHash(key+6.);
    int resistance=int(floor(rand*4.));
    float age=(uFloodPose.w-texelFetch(uFloodRelease,ivec2(band*4+resistance,row),0).r)/3.;
    if(age<=0.) return;
    float travel=1.-exp(-.75*age);
    float angle=(rand-.38)*2.4*travel;
    vec3 arm=p-pivot;
    vec3 rotated=vec3(arm.x,cos(angle)*arm.y-sin(angle)*arm.z,sin(angle)*arm.y+cos(angle)*arm.z);
    pivot.xy+=vec2((rand-.5)*1.4,2.5+4.*rand)*travel;
    pivot.z=max(.42,pivot.z-2.1*age*age);
    vec3 end=pivot+rotated;
    end.z=max(.03,end.z);
    center=floodWorld(uFloodOrigin.xyz+end*uFloodOrigin.w,-uFloodPose.x);
    floodTurn=vec4(sin(.5*angle),0.,0.,cos(.5*angle));
}
void modifySplatRotationScale(vec3 originalCenter,vec3 modifiedCenter,inout vec4 rotation,inout vec3 scale) {
    rotation=vec4(floodTurn.w*rotation.xyz+rotation.w*floodTurn.xyz+cross(floodTurn.xyz,rotation.xyz),
                  floodTurn.w*rotation.w-dot(floodTurn.xyz,rotation.xyz));
}
void modifySplatColor(vec3 center,inout vec4 color) {}
