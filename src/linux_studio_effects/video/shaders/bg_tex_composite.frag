$HEADER$
uniform sampler2D u_bg;
uniform sampler2D u_alpha;
void main(void) {
    vec3 fg = texture2D(texture0, tex_coord0).rgb;
    vec3 bg = texture2D(u_bg, tex_coord0).rgb;
    float a = clamp(texture2D(u_alpha, tex_coord0).r, 0.0, 1.0);
    gl_FragColor = vec4(mix(bg, fg, a), 1.0);
}
