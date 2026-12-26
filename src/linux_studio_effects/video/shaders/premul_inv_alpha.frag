$HEADER$
uniform sampler2D u_alpha;
void main(void) {
    vec3 c = texture2D(texture0, tex_coord0).rgb;
    vec3 c_lin = pow(max(c, vec3(0.0)), vec3(2.2));
    float a = clamp(texture2D(u_alpha, tex_coord0).r, 0.0, 1.0);
    float w = smoothstep(0.05, 0.75, 1.0 - a) * 0.999 + 0.001;
    gl_FragColor = vec4(c_lin * w, w);
}
