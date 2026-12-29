using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;

// Purely visual dark drafting-grid backdrop and subtle per-arena ambient glow,
// replacing Unity's default brown-grey procedural skybox. Built entirely at
// runtime with no extra assets, and skipped on headless (GraphicsDeviceType.Null)
// builds so training and eval incur zero overhead.
public static class BackdropSetup
{
    const float FLOOR_Y = -1.5f;
    const float GRID_MARGIN = 900f;
    const float GRID_TILE_WORLD = 100f; // one major cell = 100 world units (5x5 minor cells of 20u)
    const int GRID_TEX_SIZE = 256;
    const int GLOW_TEX_SIZE = 256;
    const float GLOW_HALF_EXTENT = 220f;

    // Deep midnight navy-slate palette (sRGB values; textures use default sRGB sampling).
    static readonly Color32 BgColor = new Color32(12, 16, 24, 255);          // #0c1018
    static readonly Color32 MinorLineColor = new Color32(19, 26, 39, 255);   // #131a27
    static readonly Color32 MajorLineColor = new Color32(28, 39, 57, 255);   // #1c2739
    static readonly Color32 CrosshairColor = new Color32(45, 62, 90, 255);   // #2d3e5a

    public static void Apply(List<SwarmManager> managers)
    {
        if (SystemInfo.graphicsDeviceType == GraphicsDeviceType.Null)
        {
            return;
        }

        Shader shader = Shader.Find("Sprites/Default");
        if (shader == null)
        {
            shader = Shader.Find("Unlit/Texture");
        }
        if (shader == null)
        {
            return;
        }

        ConfigureCamera();

        float minX = 0f, maxX = 0f, minZ = 0f, maxZ = 0f;
        float floorY = FLOOR_Y;
        if (managers != null && managers.Count > 0)
        {
            Vector3 p0 = managers[0].transform.position;
            minX = maxX = p0.x;
            minZ = maxZ = p0.z;
            if (managers[0].floorRenderer != null)
            {
                floorY = managers[0].floorRenderer.bounds.max.y;
            }
            for (int i = 1; i < managers.Count; i++)
            {
                Vector3 p = managers[i].transform.position;
                if (p.x < minX) minX = p.x;
                if (p.x > maxX) maxX = p.x;
                if (p.z < minZ) minZ = p.z;
                if (p.z > maxZ) maxZ = p.z;
            }
        }

        GameObject root = new GameObject("VisualBackdrop");
        BuildGridPlane(root.transform, shader, minX - GRID_MARGIN, maxX + GRID_MARGIN,
                       minZ - GRID_MARGIN, maxZ + GRID_MARGIN, floorY - 0.35f);

        if (managers != null)
        {
            Material glowMat = BuildGlowMaterial(shader);
            Mesh glowMesh = BuildQuadMesh(GLOW_HALF_EXTENT, GLOW_HALF_EXTENT, 1f, 1f);
            for (int i = 0; i < managers.Count; i++)
            {
                SwarmManager m = managers[i];
                GameObject glowGo = new GameObject("ArenaGlow_" + i);
                glowGo.transform.SetParent(root.transform, false);
                glowGo.transform.position = new Vector3(m.transform.position.x, floorY - 0.20f, m.transform.position.z);
                MeshFilter mf = glowGo.AddComponent<MeshFilter>();
                mf.sharedMesh = glowMesh;
                MeshRenderer mr = glowGo.AddComponent<MeshRenderer>();
                mr.shadowCastingMode = ShadowCastingMode.Off;
                mr.receiveShadows = false;
                mr.sharedMaterial = glowMat;
            }
        }
    }

    static void ConfigureCamera()
    {
        Camera cam = Camera.main;
        if (cam == null)
        {
            cam = Object.FindFirstObjectByType<Camera>();
        }
        if (cam != null)
        {
            cam.clearFlags = CameraClearFlags.SolidColor;
            cam.backgroundColor = new Color(BgColor.r / 255f, BgColor.g / 255f, BgColor.b / 255f, 1f);
        }
    }

    static void BuildGridPlane(Transform parent, Shader shader,
                               float minX, float maxX, float minZ, float maxZ, float y)
    {
        float cx = (minX + maxX) * 0.5f;
        float cz = (minZ + maxZ) * 0.5f;
        float halfX = (maxX - minX) * 0.5f;
        float halfZ = (maxZ - minZ) * 0.5f;
        float tilesX = (maxX - minX) / GRID_TILE_WORLD;
        float tilesZ = (maxZ - minZ) / GRID_TILE_WORLD;

        GameObject go = new GameObject("DraftingGrid");
        go.transform.SetParent(parent, false);
        go.transform.position = new Vector3(cx, y, cz);

        MeshFilter mf = go.AddComponent<MeshFilter>();
        mf.sharedMesh = BuildQuadMesh(halfX, halfZ, tilesX, tilesZ);

        MeshRenderer mr = go.AddComponent<MeshRenderer>();
        mr.shadowCastingMode = ShadowCastingMode.Off;
        mr.receiveShadows = false;

        Material mat = new Material(shader);
        mat.mainTexture = BuildGridTexture();
        mat.color = Color.white;
        mat.renderQueue = 2990;
        mr.sharedMaterial = mat;
    }

    static Texture2D BuildGridTexture()
    {
        Texture2D tex = new Texture2D(GRID_TEX_SIZE, GRID_TEX_SIZE, TextureFormat.RGBA32, true);
        tex.wrapMode = TextureWrapMode.Repeat;
        tex.filterMode = FilterMode.Trilinear;
        tex.anisoLevel = 4;

        Color32[] pixels = new Color32[GRID_TEX_SIZE * GRID_TEX_SIZE];
        int step = GRID_TEX_SIZE / 5; // 5 minor cells per major cell (100u / 5 = 20u)
        int crossLen = 6;
        for (int y = 0; y < GRID_TEX_SIZE; y++)
        {
            for (int x = 0; x < GRID_TEX_SIZE; x++)
            {
                bool onMajor = (x == 0 || y == 0 || x == GRID_TEX_SIZE - 1 || y == GRID_TEX_SIZE - 1);
                bool onMinor = (x % step == 0 || y % step == 0);
                bool onCross = ((x <= crossLen || x >= GRID_TEX_SIZE - 1 - crossLen) && (y <= 1 || y >= GRID_TEX_SIZE - 2))
                            || ((y <= crossLen || y >= GRID_TEX_SIZE - 1 - crossLen) && (x <= 1 || x >= GRID_TEX_SIZE - 2));

                Color32 c = BgColor;
                if (onCross) c = CrosshairColor;
                else if (onMajor) c = MajorLineColor;
                else if (onMinor) c = MinorLineColor;
                pixels[y * GRID_TEX_SIZE + x] = c;
            }
        }
        tex.SetPixels32(pixels);
        tex.Apply(true, true);
        return tex;
    }

    static Material BuildGlowMaterial(Shader shader)
    {
        Texture2D tex = new Texture2D(GLOW_TEX_SIZE, GLOW_TEX_SIZE, TextureFormat.RGBA32, false);
        tex.wrapMode = TextureWrapMode.Clamp;
        tex.filterMode = FilterMode.Bilinear;

        Color32[] pixels = new Color32[GLOW_TEX_SIZE * GLOW_TEX_SIZE];
        // Arena covers [-100, 100] inside a [-220, 220] glow quad -> half-width ~ 0.4545 in UV radius
        for (int y = 0; y < GLOW_TEX_SIZE; y++)
        {
            float ny = (y + 0.5f) / GLOW_TEX_SIZE * 2f - 1f;
            for (int x = 0; x < GLOW_TEX_SIZE; x++)
            {
                float nx = (x + 0.5f) / GLOW_TEX_SIZE * 2f - 1f;
                // Rounded-square distance from arena perimeter so the glow hugs the arena cleanly
                float dx = Mathf.Max(Mathf.Abs(nx) - 0.36f, 0f);
                float dz = Mathf.Max(Mathf.Abs(ny) - 0.36f, 0f);
                float dist = Mathf.Sqrt(dx * dx + dz * dz) / 0.56f;
                float falloff = Mathf.Clamp01(1f - dist);
                // Smooth cubic falloff
                float glow = falloff * falloff * (3f - 2f * falloff);
                // Soft cool indigo-teal halo around the arena walls
                byte r = (byte)Mathf.RoundToInt(Mathf.Lerp(40f, 62f, glow));
                byte g = (byte)Mathf.RoundToInt(Mathf.Lerp(56f, 92f, glow));
                byte b = (byte)Mathf.RoundToInt(Mathf.Lerp(88f, 138f, glow));
                byte a = (byte)Mathf.RoundToInt(glow * 145f);
                pixels[y * GLOW_TEX_SIZE + x] = new Color32(r, g, b, a);
            }
        }
        tex.SetPixels32(pixels);
        tex.Apply(false, true);

        Material mat = new Material(shader);
        mat.mainTexture = tex;
        mat.color = Color.white;
        mat.renderQueue = 2995;
        return mat;
    }

    // Single-sided upward-facing (+Y normal in Unity left-handed coords) quad.
    static Mesh BuildQuadMesh(float halfX, float halfZ, float uMax, float vMax)
    {
        Mesh mesh = new Mesh();
        mesh.name = "BackdropQuad";
        mesh.vertices = new Vector3[]
        {
            new Vector3(-halfX, 0f, -halfZ),
            new Vector3(-halfX, 0f,  halfZ),
            new Vector3( halfX, 0f,  halfZ),
            new Vector3( halfX, 0f, -halfZ),
        };
        mesh.uv = new Vector2[]
        {
            new Vector2(0f, 0f),
            new Vector2(0f, vMax),
            new Vector2(uMax, vMax),
            new Vector2(uMax, 0f),
        };
        mesh.triangles = new int[] { 0, 1, 2, 0, 2, 3 };
        mesh.RecalculateNormals();
        mesh.RecalculateBounds();
        return mesh;
    }
}
