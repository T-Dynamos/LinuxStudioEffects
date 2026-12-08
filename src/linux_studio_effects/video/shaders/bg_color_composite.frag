$HEADER$
uniform sampler2D u_alpha;
uniform vec3 u_bg_color;
void main(void) {
    vec3 fg = texture2D(texture0, tex_coord0).rgb;
    float a = clamp(texture2D(u_alpha, tex_coord0).r, 0.0, 1.0);
    gl_FragColor = vec4(mix(u_bg_color, fg, a), 1.0);
}
