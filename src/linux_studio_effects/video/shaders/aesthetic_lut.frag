$HEADER$
uniform sampler2D u_lut;
uniform float u_lut_size;
uniform float u_strength;
uniform float u_is_yuv;
uniform float u_is_bgr;
uniform vec3 u_domain_min;
uniform vec3 u_domain_max;
void main(void) {
    vec3 c = texture2D(texture0, tex_coord0).rgb;
    vec3 rgb;
    if (u_is_yuv > 0.5) {
        float cb = c.g - 128.0 / 255.0;
        float cr = c.b - 128.0 / 255.0;
        rgb = clamp(
            vec3(
                c.r + 1.402 * cr,
                c.r - 0.344136 * cb - 0.714136 * cr,
                c.r + 1.772 * cb
            ),
            0.0,
            1.0
        );
    } else if (u_is_bgr > 0.5) {
        rgb = c.bgr;
    } else {
        rgb = c;
    }

    vec3 span = max(u_domain_max - u_domain_min, vec3(1e-5));
    vec3 norm_rgb = clamp((rgb - u_domain_min) / span, 0.0, 1.0);
    float n = u_lut_size;
    float b_scaled = norm_rgb.b * (n - 1.0);
    float b0 = floor(b_scaled);
    float b1 = min(b0 + 1.0, n - 1.0);
    float bf = b_scaled - b0;
    float v = (0.5 + norm_rgb.g * (n - 1.0)) / n;
    float u0 = (b0 * n + 0.5 + norm_rgb.r * (n - 1.0)) / (n * n);
    float u1 = (b1 * n + 0.5 + norm_rgb.r * (n - 1.0)) / (n * n);
    vec3 c0 = texture2D(u_lut, vec2(u0, v)).rgb;
    vec3 c1 = texture2D(u_lut, vec2(u1, v)).rgb;
    vec3 lut_rgb = mix(c0, c1, bf);
    vec3 out_rgb = mix(rgb, lut_rgb, clamp(u_strength, 0.0, 1.0));

    if (u_is_yuv > 0.5) {
        float yo = clamp(0.299 * out_rgb.r + 0.587 * out_rgb.g + 0.114 * out_rgb.b, 0.0, 1.0);
        float uo = clamp(128.0 / 255.0 - 0.168736 * out_rgb.r - 0.331264 * out_rgb.g + 0.5 * out_rgb.b, 0.0, 1.0);
        float vo = clamp(128.0 / 255.0 + 0.5 * out_rgb.r - 0.418688 * out_rgb.g - 0.081312 * out_rgb.b, 0.0, 1.0);
        gl_FragColor = vec4(yo, uo, vo, 1.0);
    } else if (u_is_bgr > 0.5) {
        gl_FragColor = vec4(out_rgb.bgr, 1.0);
    } else {
        gl_FragColor = vec4(out_rgb, 1.0);
    }
}
