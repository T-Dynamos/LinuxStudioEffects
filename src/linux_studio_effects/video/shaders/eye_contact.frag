$HEADER$
uniform vec4 u_l_eye;
uniform vec4 u_r_eye;
uniform vec2 u_l_shift;
uniform vec2 u_r_shift;
uniform float u_l_gain;
uniform float u_r_gain;

vec2 eye_offset(vec2 uv, vec4 eye, vec2 shift, float gain) {
    if (gain <= 0.001) {
        return vec2(0.0);
    }
    vec2 d = (uv - eye.xy) / max(eye.zw, vec2(1e-4));
    float r = length(d);
    if (r >= 1.0) {
        return vec2(0.0);
    }
    float w = smoothstep(1.0, 0.22, r);
    return -shift * (w * gain);
}

void main(void) {
    vec2 uv = tex_coord0;
    vec2 off = eye_offset(uv, u_l_eye, u_l_shift, u_l_gain)
             + eye_offset(uv, u_r_eye, u_r_shift, u_r_gain);
    vec2 warped = clamp(uv + off, vec2(0.0), vec2(1.0));
    gl_FragColor = vec4(texture2D(texture0, warped).rgb, 1.0);
}
