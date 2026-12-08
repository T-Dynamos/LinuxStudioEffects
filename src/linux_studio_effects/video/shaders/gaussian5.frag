$HEADER$
uniform vec2 u_step;
void main(void) {
    vec4 s0 = texture2D(texture0, tex_coord0 - 2.0 * u_step) * 0.0625;
    vec4 s1 = texture2D(texture0, tex_coord0 - 1.0 * u_step) * 0.25;
    vec4 s2 = texture2D(texture0, tex_coord0) * 0.375;
    vec4 s3 = texture2D(texture0, tex_coord0 + 1.0 * u_step) * 0.25;
    vec4 s4 = texture2D(texture0, tex_coord0 + 2.0 * u_step) * 0.0625;
    gl_FragColor = s0 + s1 + s2 + s3 + s4;
}
