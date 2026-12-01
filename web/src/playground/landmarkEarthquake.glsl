uniform vec4 uQuakeBaseHeight;
uniform vec3 uQuakeCell;
uniform vec2 uQuakeHalfSpan;
uniform float uQuakeShowTension;
uniform float uQuakeTime;
uniform vec4 uQuakeFrame; // base displacement xy and roof drift xy in proxy heights
uniform vec3 uQuakeGrid;
uniform float uQuakeStrainLimit;
uniform vec4 uMeteorLight; // world-space position.xyz, intensity.w
uniform float uMeteorFlash;
uniform sampler2D uQuakeBreaks;
#ifdef RAPIER_CHUNKS
uniform highp sampler2D uChunkPose;
uniform vec2 uChunkPoseSize;
#ifdef SPLAT_BODY_IDS
uniform highp sampler2D uClumpIds;
#endif
#endif

#ifdef WESTMOUNT_RUBBLE
uniform highp sampler2D uRubbleIds;
uniform highp sampler2D uRubbleShapes;
ivec2 rubbleIds() {
    uint index = splat.index;
    vec4 bytes = round(texelFetch(uRubbleIds, ivec2(int(index % 1024u), int(index / 1024u)), 0) * 255.0);
    return ivec2(bytes.xz + 256.0 * bytes.yw);
}
vec4 rubbleShape(int id, int field) {
    int offset = 2 * id + field;
    return texelFetch(uRubbleShapes, ivec2(offset % 256, offset / 256), 0);
}
#endif

vec4 quakeRotation;
float quakeDust;
float quakeTension;
float quakeGrain;

float quakeHash(vec3 cell, vec3 seed) {
    return fract(sin(dot(cell, seed)) * 43758.5453);
}

vec3 quakeTurn(vec4 rotation, vec3 offset) {
    vec3 t = 2.0 * cross(rotation.xyz, offset);
    return offset + rotation.w * t + cross(rotation.xyz, t);
}

void applyMeteorLight(vec3 worldCenter, inout vec3 rgb) {
    // Most of the flash is already in uMeteorLight.w; keep a small extra pop at impact.
    float intensity = uMeteorLight.w + 0.12 * uMeteorFlash;
    if (intensity < 0.001) return;
    vec3 delta = worldCenter - uMeteorLight.xyz;
    float height = max(uQuakeBaseHeight.w, 0.05);
    // Tighter than a scene-wide wash: a warm local glow that leaves albedo readable.
    float atten = intensity / (1.0 + dot(delta, delta) * 8.0 / (height * height));
    // Molten orange #ff7a1a, clamped so a close splat cannot blow out to white.
    rgb += vec3(1.0, 0.478, 0.102) * min(atten, 0.55);
}

vec3 quakeCell(vec3 local, float height) {
    vec3 uv = vec3(0.5 + 0.5*local.xy/uQuakeHalfSpan, local.z/height);
    return clamp(floor(uv*uQuakeGrid), vec3(0.0), uQuakeGrid-1.0);
}

float quakeRelease(vec3 cell) {
    vec2 sampleUV = (vec2(cell.x + cell.y*uQuakeGrid.x, cell.z) + 0.5) /
        vec2(uQuakeGrid.x*uQuakeGrid.y, uQuakeGrid.z);
    vec2 bytes = floor(textureLod(uQuakeBreaks, sampleUV, 0.0).rg * 255.0 + 0.5);
    return dot(bytes, vec2(1.0,256.0)) * 0.001;
}

float quakeRelativeTension(vec3 local, float release, float height) {
    float z = clamp(local.z/height, 0.0, 1.0);
    vec2 fiber = clamp(local.xy/uQuakeHalfSpan, -1.0, 1.0);
    float tensileStrain = max(0.0, -1.5*(1.0-z)*dot(fiber, uQuakeFrame.zw));
    return uQuakeTime <= release ? clamp(tensileStrain/uQuakeStrainLimit, 0.0, 1.0) : 0.0;
}

#ifdef RAPIER_CHUNKS
int quakeChunkId(vec3 cell) {
    vec2 sampleUV = (vec2(cell.x + cell.y*uQuakeGrid.x, cell.z) + 0.5) /
        vec2(uQuakeGrid.x*uQuakeGrid.y, uQuakeGrid.z);
    vec2 bytes = floor(textureLod(uQuakeBreaks, sampleUV, 0.0).rg * 255.0 + 0.5);
    return int(bytes.x);
}

vec4 quakePoseTexel(int chunk, int row) {
    vec2 uv = (vec2(float(chunk), float(row)) + 0.5) / uChunkPoseSize;
    return textureLod(uChunkPose, uv, 0.0);
}

#ifdef SPLAT_BODY_IDS
int quakeClumpIdFromSplat() {
    uint index = splat.index;
    vec4 bytes = round(texelFetch(uClumpIds, ivec2(int(index % 1024u), int(index / 1024u)), 0) * 255.0);
    return int(bytes.x + 256.0 * bytes.y);
}
#endif

void modifySplatCenter(inout vec3 center) {
    quakeRotation = vec4(0.0, 0.0, 0.0, 1.0);
    quakeDust = 0.0;
    quakeTension = 0.0;
    quakeGrain = 0.0;
    vec3 local = center - uQuakeBaseHeight.xyz;
    float height = uQuakeBaseHeight.w;
#ifdef SPLAT_BODY_IDS
    int chunk = quakeClumpIdFromSplat();
#else
    int chunk = 0;
    if (local.z > 0.0) chunk = quakeChunkId(quakeCell(local, height));
#endif
    vec4 rest = quakePoseTexel(chunk, 0);
    vec4 pose = quakePoseTexel(chunk, 1);
    quakeRotation = quakePoseTexel(chunk, 2);
    if (dot(quakeRotation, quakeRotation) < 0.5) quakeRotation = vec4(0.0, 0.0, 0.0, 1.0);
    quakeTension = rest.w;
    vec3 offset = quakeTurn(quakeRotation, local - rest.xyz);
    center = uQuakeBaseHeight.xyz + pose.xyz + offset;
#ifdef SAND_GRAINS
    // Sand castle only. pose.w is the time this clump broke free (0 = still
    // bonded; writeChunkPoses never writes Infinity/NaN). Each splat
    // then follows a short ballistic grain path so the clump reads as sand
    // around 0.075 m rather than a solid 0.5 m block.
    float releasedAt = pose.w;
    if (releasedAt > 0.001 && uQuakeTime > releasedAt) {
        float t = uQuakeTime - releasedAt;
        float h1 = quakeHash(local + rest.xyz, vec3(12.9898, 78.233, 45.164));
        float h2 = quakeHash(local + rest.xyz, vec3(39.346, 11.135, 93.247));
        float h3 = quakeHash(local + rest.xyz, vec3(67.521, 23.891, 8.314));
        vec3 kick = vec3(h1, h2, h3) * 2.0 - 1.0;
        vec3 outward = local - rest.xyz;
        float ol = max(length(outward), 1e-4);
        vec3 v0 = 0.65 * kick + 0.25 * (outward / ol) + vec3(0.0, 0.0, 0.2 + 0.45 * h3);
        float groundZ = uQuakeBaseHeight.z + 0.02 + 0.07 * h2;
        vec3 proposed = center + v0 * t + vec3(0.0, 0.0, -4.9 * t * t);
        if (proposed.z <= groundZ) {
            float tLand = t;
            float A = 4.9;
            float B = -v0.z;
            float C = groundZ - center.z;
            float disc = B * B - 4.0 * A * C;
            if (disc >= 0.0 && abs(A) > 1e-6) {
                float root = sqrt(disc);
                float r1 = (-B - root) / (2.0 * A);
                float r2 = (-B + root) / (2.0 * A);
                float hit = r1 > 0.0 ? r1 : r2;
                if (hit > 0.0) tLand = hit;
            }
            float tSlide = max(0.0, t - tLand);
            float damp = exp(-3.2 * tSlide);
            proposed.xy = center.xy + v0.xy * (tLand + (1.0 - damp) / 3.2);
            proposed.z = groundZ;
        }
        center = proposed;
        quakeGrain = 1.0;
    }
#endif
    float dropped = max(0.0, rest.z - pose.z);
    quakeDust = 0.13 * smoothstep(0.02 * height, 0.12 * height, dropped)
        * (1.0 - smoothstep(0.35 * height, 0.85 * height, pose.z));
}

void modifySplatRotationScale(vec3 originalCenter, vec3 modifiedCenter, inout vec4 rotation, inout vec3 scale) {
    rotation = quatMul(quakeRotation, rotation);
#ifdef SAND_GRAINS
    if (quakeGrain > 0.5) {
        // Shrink released splats so they read as sand grains, not a rigid block.
        scale *= 0.55;
    }
#endif
}

void modifySplatColor(vec3 center, inout vec4 color) {
    if (uQuakeShowTension < 0.5) {
        color.rgb = mix(color.rgb, vec3(0.50, 0.46, 0.40), quakeDust);
        applyMeteorLight(center, color.rgb);
        return;
    }
#ifdef GSPLAT_WORKBUFFER_GEOMETRY
    quakeTension = 0.0;
    vec3 local = (matrix_model * vec4(getCenter(), 1.0)).xyz - uQuakeBaseHeight.xyz;
    float height = uQuakeBaseHeight.w;
#ifdef SPLAT_BODY_IDS
    quakeTension = clamp(quakePoseTexel(quakeClumpIdFromSplat(), 0).w, 0.0, 1.0);
#else
    if (local.z > 0.0) {
        int chunk = quakeChunkId(quakeCell(local, height));
        quakeTension = clamp(quakePoseTexel(chunk, 0).w, 0.0, 1.0);
    }
#endif
#endif
    const vec3 blue = vec3(0.18, 0.39, 0.91);
    const vec3 cyan = vec3(0.21, 0.79, 0.91);
    const vec3 gold = vec3(1.00, 0.81, 0.22);
    const vec3 red = vec3(0.95, 0.18, 0.20);
    vec3 heat = mix(blue, cyan, clamp(3.0 * quakeTension, 0.0, 1.0));
    heat = mix(heat, gold, clamp(3.0 * quakeTension - 1.0, 0.0, 1.0));
    heat = mix(heat, red, clamp(3.0 * quakeTension - 2.0, 0.0, 1.0));
    float luminance = dot(clamp(color.rgb, 0.0, 1.0), vec3(0.2126, 0.7152, 0.0722));
    color.rgb = heat * mix(0.52, 1.0, luminance);
    applyMeteorLight(center, color.rgb);
}
#else
void modifySplatCenter(inout vec3 center) {
    quakeRotation = vec4(0.0, 0.0, 0.0, 1.0);
    quakeDust = 0.0;
    quakeTension = 0.0;
    vec3 local = center - uQuakeBaseHeight.xyz;
    float height = uQuakeBaseHeight.w;
    // A common ground motion ramps in before fragments begin to separate.
    vec2 shake = uQuakeFrame.xy * height;
    center.xy += shake;

    float foundation = 0.045 * height;
    if (local.z <= foundation) return;

    #ifdef WESTMOUNT_RUBBLE
        ivec2 pieces = rubbleIds();
        vec3 pivot = rubbleShape(pieces.x, 0).xyz - uQuakeBaseHeight.xyz;
        vec3 extents = rubbleShape(pieces.x, 1).xyz;
        float release = rubbleShape(pieces.x, 0).w;
        vec3 seed = vec3(float(pieces.x % 29), float(pieces.x / 29), 1.0);
        vec3 restPivot = pivot;
    #else
        vec3 cell = quakeCell(local, height);
        vec3 pivot = (cell + 0.5) * uQuakeCell - vec3(uQuakeHalfSpan, 0.0);
        vec3 extents = uQuakeCell * vec3(0.53, 0.53, 0.52);
        vec3 seed = cell;
        float release = quakeRelease(cell);
    #endif

    float delay = quakeHash(seed, vec3(18.1, 9.2, 57.4));
    float drift = quakeHash(seed, vec3(12.9, 78.2, 37.7));
    float roll = quakeHash(seed, vec3(61.7, 15.6, 11.9));
    float elevation = clamp(pivot.z / height, 0.0, 1.0);
    if (uQuakeShowTension > 0.5) {
        quakeTension = quakeRelativeTension(local, release, height);
    }
    float fallTime = max(0.0, uQuakeTime - release);
    if (fallTime == 0.0) {
        // The upper structure sways more than the foundation before release.
        float z = clamp(local.z / height, 0.0, 1.0);
        center.xy += height * uQuakeFrame.zw * (0.5*z*z*(3.0-z));
        return;
    }

    float drop = max(0.02 * height, pivot.z - height * (0.10 + 0.12 * elevation + 0.08 * delay));
    float gravity = 1.65 * height;
    #ifdef WESTMOUNT_RUBBLE
        drop = max(0.0, pivot.z - extents.z);
    #endif
    float impactTime = sqrt(2.0 * drop / gravity);
    float airborne = min(fallTime, impactTime);
    float groundTime = max(0.0, fallTime - impactTime);
    float slide = groundTime / (1.0 + 4.8 * groundTime);
    float bounce = sin(3.14159 * clamp(groundTime / 0.26, 0.0, 1.0));
    float lift = 0.052 * gravity * impactTime * bounce;

    vec2 direction = normalize(vec2(2.0 * drift - 1.0, (roll < 0.48 ? -1.0 : 1.0) * (0.32 + delay)));
    float speed = height * (0.09 + 0.30 * elevation) * (0.7 + 0.6 * drift);
    #ifdef WESTMOUNT_RUBBLE
        speed *= 0.55 + 0.30 * delay;
    #endif
    // Hold a permanent rotated pose and taper the ground slide to a stop.
    float turn = smoothstep(0.0, impactTime + 0.40, fallTime);
    float angle = turn * (roll * 2.4 - 1.2 + (roll < 0.5 ? -0.46 : 0.46));
    vec3 axis = normalize(vec3(-direction.y, direction.x, drift - 0.5));
    quakeRotation = vec4(axis * sin(angle * 0.5), cos(angle * 0.5));

    vec3 offset = quakeTurn(quakeRotation, local - pivot);
    // The projected fragment extents keep most rubble above the ground plane.
    float bottom = min(pivot.z, dot(
        abs(quakeTurn(vec4(-quakeRotation.xyz, quakeRotation.w), vec3(0.0, 0.0, 1.0))),
        extents
    ));
    pivot.z = max(bottom, pivot.z - 0.5 * gravity * airborne * airborne + lift);
    center = uQuakeBaseHeight.xyz + pivot + offset;
    center.xy += shake + direction * speed * (airborne + slide);
    #ifdef WESTMOUNT_RUBBLE
        // Children follow their parent rigidly until contact. Ease into each
        // chip's own resting pose to keep the impact frame continuous.
        if (pieces.y != pieces.x && groundTime > 0.0) {
            float settle = smoothstep(0.0, 0.48, groundTime);
            vec3 chipPivot = rubbleShape(pieces.y, 0).xyz - uQuakeBaseHeight.xyz;
            vec3 chipExtent = rubbleShape(pieces.y, 1).xyz;
            vec3 hashSeed = vec3(float(pieces.y % 31), float(pieces.y / 31), 2.0);
            float azimuth = 6.283185 * quakeHash(hashSeed, vec3(6.9, 19.1, 42.7));
            vec2 scatter = vec2(cos(azimuth), sin(azimuth));
            float spin = settle * (quakeHash(hashSeed, vec3(2.5, 47.1, 9.7)) - 0.5) * 2.8;
            vec4 chipTurn = vec4(vec3(-scatter.y, scatter.x, 0.0) * sin(0.5*spin), cos(0.5*spin));
            vec3 chipOffset = quakeTurn(quakeRotation, local - chipPivot);
            vec3 chipCenter = pivot + quakeTurn(quakeRotation, chipPivot - restPivot);
            quakeRotation = quatMul(chipTurn, quakeRotation);
            float chipBottom = dot(abs(quakeTurn(vec4(-quakeRotation.xyz, quakeRotation.w),
                vec3(0.0, 0.0, 1.0))), chipExtent);
            center += quakeTurn(chipTurn, chipOffset) - chipOffset;
            center.xy += settle * scatter * min(0.10*height, length(extents)*0.9);
            center.z += settle * (chipBottom - chipCenter.z);
        }
    #endif
    quakeDust = 0.13 * sin(3.14159 * clamp(groundTime / 0.65, 0.0, 1.0));
}

void modifySplatRotationScale(vec3 originalCenter, vec3 modifiedCenter, inout vec4 rotation, inout vec3 scale) {
    rotation = quatMul(quakeRotation, rotation);
}

void modifySplatColor(vec3 center, inout vec4 color) {
    if (uQuakeShowTension < 0.5) {
        color.rgb = mix(color.rgb, vec3(0.50, 0.46, 0.40), quakeDust);
        applyMeteorLight(center, color.rgb);
        return;
    }

    #ifdef GSPLAT_WORKBUFFER_GEOMETRY
        // A color-only work-buffer update skips modifySplatCenter.
        quakeTension = 0.0;
        vec3 local = (matrix_model * vec4(getCenter(), 1.0)).xyz - uQuakeBaseHeight.xyz;
        float height = uQuakeBaseHeight.w;
        float foundation = 0.045 * height;
        if (local.z > foundation) {
            #ifdef WESTMOUNT_RUBBLE
                float release = rubbleShape(rubbleIds().x, 0).w;
            #else
                float release = quakeRelease(quakeCell(local, height));
            #endif
            quakeTension = quakeRelativeTension(local, release, height);
        }
    #endif

    const vec3 blue = vec3(0.18, 0.39, 0.91);
    const vec3 cyan = vec3(0.21, 0.79, 0.91);
    const vec3 gold = vec3(1.00, 0.81, 0.22);
    const vec3 red = vec3(0.95, 0.18, 0.20);
    vec3 heat = mix(blue, cyan, clamp(3.0 * quakeTension, 0.0, 1.0));
    heat = mix(heat, gold, clamp(3.0 * quakeTension - 1.0, 0.0, 1.0));
    heat = mix(heat, red, clamp(3.0 * quakeTension - 2.0, 0.0, 1.0));
    float luminance = dot(clamp(color.rgb, 0.0, 1.0), vec3(0.2126, 0.7152, 0.0722));
    color.rgb = heat * mix(0.52, 1.0, luminance);
    applyMeteorLight(center, color.rgb);
}
#endif
