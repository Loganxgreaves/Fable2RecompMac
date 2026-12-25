// Clip-position probe (diagnostic).
//
// Runs with the GUEST's own vertex shader and is drawn as a single point per pass, so the pixel it lights IS the screen
// position of that vertex. Nothing needs encoding: one vertex per pass gives one lit pixel, and that is the correspondence.
// This assumes nothing about matrices, palettes or coordinate spaces, which is the point.
struct ProbeFragment {
    float4 position : SV_Position;
};

float4 main(ProbeFragment input) : SV_Target {
    return float4(1.0, 1.0, 1.0, 1.0);
}
