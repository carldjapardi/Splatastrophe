// Span-wide displacement keeps adjacent deck, cable and hanger samples connected.
uniform vec4 uQuakeBaseHeight;
uniform vec2 uQuakeHalfSpan;
uniform vec4 uQuakeFrame;
uniform float uQuakeShowTension;
float bridgeBend;
void modifySplatCenter(inout vec3 center) {
    vec3 p = center-uQuakeBaseHeight.xyz;
    float station = clamp(p.x/uQuakeHalfSpan.x,-1.,1.);
    float mode = cos(station*1.5707963);
    float elevation = clamp(p.z/uQuakeBaseHeight.w,0.,1.);
    float response = uQuakeFrame.z * mode * smoothstep(0.,.20,elevation);
    center.xy += uQuakeFrame.xy * uQuakeBaseHeight.w;
    center.y += 2.6*uQuakeBaseHeight.w*response;
    center.z += .5*uQuakeBaseHeight.w*uQuakeFrame.w*mode*elevation;
    bridgeBend = clamp(26.*max(0.,response*p.y/uQuakeHalfSpan.y),0.,1.);
}
void modifySplatRotationScale(vec3 originalCenter, vec3 modifiedCenter, inout vec4 rotation, inout vec3 scale) {}
void modifySplatColor(vec3 center, inout vec4 color) {
    if (uQuakeShowTension > .5) {
        color.rgb = mix(mix(vec3(.07,.21,.94),vec3(.12,.83,.90),smoothstep(0.,.42,bridgeBend)),
          mix(vec3(1.,.82,.14),vec3(.93,.065,.04),smoothstep(.66,1.,bridgeBend)),smoothstep(.35,.70,bridgeBend));
    }
}
