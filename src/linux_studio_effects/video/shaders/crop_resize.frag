$HEADER$
uniform vec2 u_offset;
uniform vec2 u_scale;
void main(void) {
    vec2 uv = u_offset + tex_coord0 * u_scale;
    gl_FragColor = vec4(texture2D(texture0, uv).rgb, 1.0);
}
