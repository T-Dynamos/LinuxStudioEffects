$HEADER$
uniform sampler2D u_l1;
uniform sampler2D u_l2;
uniform sampler2D u_l3;
uniform sampler2D u_alpha;
uniform float u_strength;
void main(void) {
    vec3 c0 = texture2D(texture0, tex_coord0).rgb;
    float a = smoothstep(0.02, 0.98, clamp(texture2D(u_alpha, tex_coord0).r, 0.0, 1.0));
    float s = clamp(u_strength, 0.0, 2.0);
    float bg_lvl = clamp(s, 0.0, 1.0) * 3.0;
    float lvl = (1.0 - a) * bg_lvl;
    if (lvl <= 0.0) {
        gl_FragColor = vec4(clamp(c0, 0.0, 1.0), 1.0);
        return;
    }
    vec3 c0_lin = pow(max(c0, vec3(0.0)), vec3(2.2));
    vec4 b1 = texture2D(u_l1, tex_coord0);
    vec4 b2 = texture2D(u_l2, tex_coord0);
    vec4 b3 = texture2D(u_l3, tex_coord0);
    vec3 c1 = b1.rgb / max(b1.a, 1e-4);
    vec3 c2 = b2.rgb / max(b2.a, 1e-4);
    vec3 c3 = b3.rgb / max(b3.a, 1e-4);
    vec3 out_lin;
    if (lvl < 1.0) {
        out_lin = mix(c0_lin, c1, lvl);
    } else if (lvl < 2.0) {
        out_lin = mix(c1, c2, lvl - 1.0);
    } else {
        out_lin = mix(c2, c3, lvl - 2.0);
    }
    vec3 out_c = pow(clamp(out_lin, 0.0, 1.0), vec3(1.0 / 2.2));
    gl_FragColor = vec4(clamp(out_c, 0.0, 1.0), 1.0);
}
