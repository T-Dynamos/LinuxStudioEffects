$HEADER$
uniform sampler2D u_l1;
uniform sampler2D u_l2;
uniform sampler2D u_l3;
uniform sampler2D u_coc;
vec3 unpremul(vec4 v) {
    return v.rgb / max(v.a, 1e-4);
}
void main(void) {
    vec3 c0 = texture2D(texture0, tex_coord0).rgb;
    vec3 c1 = unpremul(texture2D(u_l1, tex_coord0));
    vec3 c2 = unpremul(texture2D(u_l2, tex_coord0));
    vec3 c3 = unpremul(texture2D(u_l3, tex_coord0));
    float coc = clamp(texture2D(u_coc, tex_coord0).r, 0.0, 1.0) * 3.0;
    vec3 out_c;
    if (coc < 1.0) {
        out_c = mix(c0, c1, coc);
    } else if (coc < 2.0) {
        out_c = mix(c1, c2, coc - 1.0);
    } else {
        out_c = mix(c2, c3, coc - 2.0);
    }
    gl_FragColor = vec4(clamp(out_c, 0.0, 1.0), 1.0);
}
