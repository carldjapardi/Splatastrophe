uniform vec4 uQuakeBaseHeight;
uniform vec2 uQuakeHalfSpan;
uniform vec4 uQuakeFrame;
uniform float uQuakeShowTension;
uniform vec4 uBridgePanel;
uniform vec3 uBridgeDeckPose;

float spanMode(vec3 local) {
    return cos(clamp(local.x/uQuakeHalfSpan.x,-1.,1.)*1.5707963);
}

float spanSway(vec3 local) {
    return uQuakeFrame.z * spanMode(local) * smoothstep(0.,.20,local.z/uQuakeBaseHeight.w);
}

bool deckPanel(vec3 local) {
    return abs(local.x/uQuakeHalfSpan.x-uBridgePanel.x) < uBridgePanel.y
        && local.z/uQuakeBaseHeight.w < uBridgePanel.w;
}

vec3 turnDeck(vec3 offset) {
    vec3 axis = vec3(0.,uBridgeDeckPose.y,0.);
    return offset + 2.*cross(axis,cross(axis,offset)+uBridgeDeckPose.z*offset);
}

void modifySplatCenter(inout vec3 center) {
    vec3 p = center-uQuakeBaseHeight.xyz;
    float elevation = clamp(p.z/uQuakeBaseHeight.w,0.,1.);
    center.xy += uQuakeFrame.xy * uQuakeBaseHeight.w;
    center.y += 2.6*uQuakeBaseHeight.w*spanSway(p);
    center.z += .5*uQuakeBaseHeight.w*uQuakeFrame.w*spanMode(p)*elevation;
    if (uBridgeDeckPose.x > 0. && deckPanel(p)) {
        vec3 pivot = vec3(uBridgePanel.x*uQuakeHalfSpan.x,0.,uBridgePanel.z*uQuakeBaseHeight.w);
        center += turnDeck(p-pivot)-(p-pivot);
        center.z -= uBridgeDeckPose.x*uQuakeBaseHeight.w;
    }
}

void modifySplatRotationScale(vec3 originalCenter, vec3 modifiedCenter, inout vec4 rotation, inout vec3 scale) {
    if (uBridgeDeckPose.x > 0. && deckPanel(originalCenter-uQuakeBaseHeight.xyz)) {
        vec3 axis = vec3(0.,uBridgeDeckPose.y,0.);
        float scalar = uBridgeDeckPose.z;
        rotation = vec4(scalar*rotation.xyz+rotation.w*axis+cross(axis,rotation.xyz),
            scalar*rotation.w-dot(axis,rotation.xyz));
    }
}

void modifySplatColor(vec3 center, inout vec4 color) {
    if (uQuakeShowTension > .5) {
        vec3 p = (matrix_model * vec4(getCenter(),1.)).xyz-uQuakeBaseHeight.xyz;
        float bridgeBend = clamp(26.*max(0.,spanSway(p)*p.y/uQuakeHalfSpan.y),0.,1.);
        if (deckPanel(p)) bridgeBend *= 1.-smoothstep(.025,.10,uBridgeDeckPose.x);
        color.rgb = mix(mix(vec3(.07,.21,.94),vec3(.12,.83,.90),smoothstep(0.,.42,bridgeBend)),
          mix(vec3(1.,.82,.14),vec3(.93,.065,.04),smoothstep(.66,1.,bridgeBend)),smoothstep(.35,.70,bridgeBend));
    }
}
