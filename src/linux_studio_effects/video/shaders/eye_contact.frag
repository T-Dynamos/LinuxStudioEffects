$HEADER$
uniform vec4 u_l_eye;
uniform vec4 u_r_eye;
uniform vec2 u_l_shift;
uniform vec2 u_r_shift;
uniform float u_l_gain;
uniform float u_r_gain;
uniform vec2 u_iris_r;
uniform float u_aspect;

void warp_eye(
    vec2 uv,
    vec4 eye,
    vec2 shift,
    float gain,
    float iris_r,
    inout vec2 off_accum,
    inout float lift_accum
) {
    if (gain <= 0.001) {
        return;
    }
    vec2 eye_rad = max(eye.zw, vec2(1e-4));
    vec2 d_open = (uv - eye.xy) / eye_rad;
    float r_open = length(d_open);

    vec2 d_sock = (uv - eye.xy) / (eye_rad * vec2(1.80, 2.35));
    float r_sock = length(d_sock);
    if (r_sock >= 1.0) {
        return;
    }

    // 1. Whole-eye socket & upper-eyelid co-movement so the eye redirects as a cohesive unit.
    float sock_w = smoothstep(1.0, 0.15, r_sock);
    float upper_mask = smoothstep(0.35, -0.85, d_open.y) * smoothstep(1.0, 0.20, r_sock);
    float down_lift = (shift.y < 0.0) ? (0.34 * upper_mask) : 0.0;
    vec2 lid_off = vec2(
        -shift.x * (0.24 * sock_w),
        -shift.y * (0.24 * sock_w + down_lift)
    );

    // 2. Rigid iris translation + smooth sclera warp inside the eye opening.
    vec2 target_uv = eye.xy + vec2(0.0, -0.05 * eye_rad.y);
    float ir_u = max(iris_r, 1e-4);
    float ir_v = max(iris_r * u_aspect, 1e-4);
    float r_iris = length(vec2((uv.x - target_uv.x) / ir_u, (uv.y - target_uv.y) / ir_v));

    float w_iris = smoothstep(1.45, 0.88, r_iris);
    float w_sclera = smoothstep(1.0, 0.18, r_open);
    float w_eye = mix(w_sclera, 1.0, w_iris) * smoothstep(1.02, 0.84, r_open);
    vec2 eye_off = -shift * w_eye;

    // Clamp eyeball source UV inside the eye opening to prevent eyelid/lash smearing into sclera.
    if (r_open < 0.96) {
        vec2 src_d = ((uv + eye_off * gain) - eye.xy) / eye_rad;
        float src_r = length(src_d);
        if (src_r > 0.94) {
            vec2 clamped_uv = eye.xy + (src_d / src_r) * (0.94 * eye_rad);
            eye_off = (clamped_uv - uv) / max(gain, 1e-4);
        }
    }

    float inside_eye = smoothstep(1.02, 0.86, r_open);
    off_accum += mix(lid_off, eye_off, inside_eye) * gain;

    if (shift.y < 0.0 && r_open < 1.0) {
        float lift_amt = clamp(-shift.y / eye_rad.y, 0.0, 1.0);
        lift_accum += 0.055 * lift_amt * gain * smoothstep(1.0, 0.25, r_open);
    }
}

void main(void) {
    vec2 uv = tex_coord0;
    vec2 off = vec2(0.0);
    float lift = 0.0;
    warp_eye(uv, u_l_eye, u_l_shift, u_l_gain, u_iris_r.x, off, lift);
    warp_eye(uv, u_r_eye, u_r_shift, u_r_gain, u_iris_r.y, off, lift);
    vec2 warped = clamp(uv + off, vec2(0.0), vec2(1.0));
    vec3 col = texture2D(texture0, warped).rgb;
    col = clamp(col * (1.0 + lift), vec3(0.0), vec3(1.0));
    gl_FragColor = vec4(col, 1.0);
}
