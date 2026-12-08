$HEADER$
uniform float u_flip_x;
uniform float u_flip_y;
void main(void) {
    vec2 uv = tex_coord0;
    if (u_flip_x > 0.5) uv.x = 1.0 - uv.x;
    if (u_flip_y > 0.5) uv.y = 1.0 - uv.y;
    gl_FragColor = vec4(texture2D(texture0, uv).rgb, 1.0);
}
