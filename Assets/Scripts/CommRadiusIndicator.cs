using UnityEngine;
using UnityEngine.Rendering;

// Optional debug visualization: a flat, semi-transparent fill disc plus a crisp
// outer ring showing a robot's IR communication radius. Parented under the robot
// in true world units so it tracks the robot smoothly with zero physics cost.
// Built entirely at runtime (no prefab or material asset needed) and gated
// behind KILOBOT_SHOW_RADIUS.
public static class CommRadiusIndicator
{
    const int SEGMENTS = 48;
    const float DEFAULT_Y_OFFSET = -0.96f;

    // Linear-space-friendly alphas (ProjectSettings ActiveColorSpace=Linear):
    // Sprites/Default is Cull Off, so meshes MUST be single-sided upward-facing
    // or every transparent pixel gets blended twice.
    const float KILOBOT_FILL_ALPHA = 0.03f;
    const float KILOBOT_RING_ALPHA = 0.48f;
    const float KILOBOT_RING_WIDTH = 0.28f;

    const float SEED_FILL_ALPHA = 0.03f;
    const float SEED_RING_ALPHA = 0.50f;
    const float SEED_RING_WIDTH = 0.26f;

    const float NEAR_CORNER_FILL_ALPHA = 0.018f;
    const float NEAR_CORNER_RING_ALPHA = 0.30f;
    const float NEAR_CORNER_RING_WIDTH = 0.20f;

    const float WALL_SEED_FILL_ALPHA = 0.01f;
    const float WALL_SEED_RING_ALPHA = 0.18f;
    const float WALL_SEED_RING_WIDTH = 0.16f;

    public enum Kind
    {
        Kilobot,
        WallSeed,
        WallSeedNearCorner,
        Seed
    }

    public struct Visual
    {
        public Renderer fillRenderer;
        public Renderer ringRenderer;
    }

    static Mesh cachedFillMesh;
    static Mesh cachedKilobotRingMesh;
    static Mesh cachedSeedRingMesh;
    static Mesh cachedNearCornerRingMesh;
    static Mesh cachedWallSeedRingMesh;

    static Material wallSeedFillMaterial;
    static Material wallSeedRingMaterial;
    static Material wallSeedNearCornerFillMaterial;
    static Material wallSeedNearCornerRingMaterial;
    static Material seedFillMaterial;
    static Material seedRingMaterial;

    public static Visual Attach(GameObject target, float radius, Kind kind, float yOffset = DEFAULT_Y_OFFSET)
    {
        Visual result = new Visual();
        if (SystemInfo.graphicsDeviceType == GraphicsDeviceType.Null)
        {
            return result;
        }
        Shader shader = FindShader();
        if (shader == null)
        {
            return result;
        }

        GameObject root = new GameObject("CommRadius");
        root.transform.SetParent(target.transform, false);
        // Counter-scale against the parent's own scale so the circle renders at
        // the exact world-unit radius regardless of the robot prefab's scale.
        Vector3 parentScale = target.transform.lossyScale;
        float invX = Mathf.Approximately(parentScale.x, 0f) ? 1f : 1f / parentScale.x;
        float invY = Mathf.Approximately(parentScale.y, 0f) ? 1f : 1f / parentScale.y;
        float invZ = Mathf.Approximately(parentScale.z, 0f) ? 1f : 1f / parentScale.z;
        root.transform.localPosition = new Vector3(0f, yOffset * invY, 0f);
        root.transform.localRotation = Quaternion.identity;
        root.transform.localScale = new Vector3(invX, invY, invZ);

        // Interior fill disc
        GameObject fillGo = new GameObject("Fill");
        fillGo.transform.SetParent(root.transform, false);
        MeshFilter fillMf = fillGo.AddComponent<MeshFilter>();
        fillMf.sharedMesh = GetFillMesh(radius);
        MeshRenderer fillMr = fillGo.AddComponent<MeshRenderer>();
        fillMr.shadowCastingMode = ShadowCastingMode.Off;
        fillMr.receiveShadows = false;

        // Crisp outer rim annulus, raised by a hair to avoid z-fighting with fill
        GameObject ringGo = new GameObject("Ring");
        ringGo.transform.SetParent(root.transform, false);
        ringGo.transform.localPosition = new Vector3(0f, 0.004f, 0f);
        MeshFilter ringMf = ringGo.AddComponent<MeshFilter>();
        ringMf.sharedMesh = GetRingMesh(radius, kind);
        MeshRenderer ringMr = ringGo.AddComponent<MeshRenderer>();
        ringMr.shadowCastingMode = ShadowCastingMode.Off;
        ringMr.receiveShadows = false;

        if (kind == Kind.Kilobot)
        {
            // Kilobot rings track their body's visual-state color, so each robot
            // needs its own material instances (never sharedMaterial).
            Color baseColor = new Color(0.96f, 0.94f, 0.88f, 1f);
            fillMr.material = BuildMaterial(shader, new Color(baseColor.r, baseColor.g, baseColor.b, KILOBOT_FILL_ALPHA));
            ringMr.material = BuildMaterial(shader, new Color(baseColor.r, baseColor.g, baseColor.b, KILOBOT_RING_ALPHA));
        }
        else
        {
            fillMr.sharedMaterial = GetFillMaterial(shader, kind);
            ringMr.sharedMaterial = GetRingMaterial(shader, kind);
        }

        result.fillRenderer = fillMr;
        result.ringRenderer = ringMr;
        return result;
    }

    static Shader FindShader()
    {
        Shader shader = Shader.Find("Sprites/Default");
        if (shader == null)
        {
            shader = Shader.Find("Unlit/Transparent");
        }
        if (shader == null)
        {
            Debug.LogError("CommRadiusIndicator: no compatible transparent shader found " +
                           "(tried Sprites/Default, Unlit/Transparent); radius circles disabled.");
        }
        return shader;
    }

    static Mesh GetFillMesh(float radius)
    {
        if (cachedFillMesh == null)
        {
            cachedFillMesh = BuildCircleMesh(radius, SEGMENTS);
        }
        return cachedFillMesh;
    }

    static Mesh GetRingMesh(float radius, Kind kind)
    {
        switch (kind)
        {
            case Kind.WallSeed:
                if (cachedWallSeedRingMesh == null)
                {
                    cachedWallSeedRingMesh = BuildRingMesh(radius - WALL_SEED_RING_WIDTH, radius, SEGMENTS);
                }
                return cachedWallSeedRingMesh;
            case Kind.WallSeedNearCorner:
                if (cachedNearCornerRingMesh == null)
                {
                    cachedNearCornerRingMesh = BuildRingMesh(radius - NEAR_CORNER_RING_WIDTH, radius, SEGMENTS);
                }
                return cachedNearCornerRingMesh;
            case Kind.Seed:
                if (cachedSeedRingMesh == null)
                {
                    cachedSeedRingMesh = BuildRingMesh(radius - SEED_RING_WIDTH, radius, SEGMENTS);
                }
                return cachedSeedRingMesh;
            default:
                if (cachedKilobotRingMesh == null)
                {
                    cachedKilobotRingMesh = BuildRingMesh(radius - KILOBOT_RING_WIDTH, radius, SEGMENTS);
                }
                return cachedKilobotRingMesh;
        }
    }

    static Material GetFillMaterial(Shader shader, Kind kind)
    {
        switch (kind)
        {
            case Kind.WallSeed:
                if (wallSeedFillMaterial == null)
                {
                    wallSeedFillMaterial = BuildMaterial(shader, new Color(0.15f, 0.70f, 0.72f, WALL_SEED_FILL_ALPHA));
                }
                return wallSeedFillMaterial;
            case Kind.WallSeedNearCorner:
                if (wallSeedNearCornerFillMaterial == null)
                {
                    wallSeedNearCornerFillMaterial = BuildMaterial(shader, new Color(0.20f, 0.60f, 0.90f, NEAR_CORNER_FILL_ALPHA));
                }
                return wallSeedNearCornerFillMaterial;
            default:
                if (seedFillMaterial == null)
                {
                    seedFillMaterial = BuildMaterial(shader, new Color(0.25f, 0.40f, 0.85f, SEED_FILL_ALPHA));
                }
                return seedFillMaterial;
        }
    }

    static Material GetRingMaterial(Shader shader, Kind kind)
    {
        switch (kind)
        {
            case Kind.WallSeed:
                if (wallSeedRingMaterial == null)
                {
                    wallSeedRingMaterial = BuildMaterial(shader, new Color(0.15f, 0.70f, 0.72f, WALL_SEED_RING_ALPHA));
                }
                return wallSeedRingMaterial;
            case Kind.WallSeedNearCorner:
                if (wallSeedNearCornerRingMaterial == null)
                {
                    wallSeedNearCornerRingMaterial = BuildMaterial(shader, new Color(0.20f, 0.60f, 0.90f, NEAR_CORNER_RING_ALPHA));
                }
                return wallSeedNearCornerRingMaterial;
            default:
                if (seedRingMaterial == null)
                {
                    seedRingMaterial = BuildMaterial(shader, new Color(0.25f, 0.40f, 0.85f, SEED_RING_ALPHA));
                }
                return seedRingMaterial;
        }
    }

    static Material BuildMaterial(Shader shader, Color color)
    {
        Material mat = new Material(shader);
        mat.color = color;
        return mat;
    }

    // Single-sided upward-facing (+Y normal in Unity left-handed coords):
    // because Sprites/Default is Cull Off, double-winding blends alpha twice.
    static Mesh BuildCircleMesh(float radius, int segments)
    {
        Mesh mesh = new Mesh();
        mesh.name = "CommRadiusFill";
        Vector3[] vertices = new Vector3[segments + 1];
        vertices[0] = Vector3.zero;
        for (int i = 0; i < segments; i++)
        {
            float angle = i * 2f * Mathf.PI / segments;
            vertices[i + 1] = new Vector3(Mathf.Cos(angle) * radius, 0f, Mathf.Sin(angle) * radius);
        }
        int[] triangles = new int[segments * 3];
        for (int i = 0; i < segments; i++)
        {
            int a = 0;
            int b = i + 1;
            int c = (i + 1) % segments + 1;
            int t = i * 3;
            triangles[t] = a;
            triangles[t + 1] = c;
            triangles[t + 2] = b;
        }
        mesh.vertices = vertices;
        mesh.triangles = triangles;
        mesh.RecalculateNormals();
        mesh.RecalculateBounds();
        return mesh;
    }

    static Mesh BuildRingMesh(float innerRadius, float outerRadius, int segments)
    {
        Mesh mesh = new Mesh();
        mesh.name = "CommRadiusRing";
        Vector3[] vertices = new Vector3[segments * 2];
        for (int i = 0; i < segments; i++)
        {
            float angle = i * 2f * Mathf.PI / segments;
            float cos = Mathf.Cos(angle);
            float sin = Mathf.Sin(angle);
            vertices[i * 2] = new Vector3(cos * innerRadius, 0f, sin * innerRadius);
            vertices[i * 2 + 1] = new Vector3(cos * outerRadius, 0f, sin * outerRadius);
        }
        int[] triangles = new int[segments * 6];
        for (int i = 0; i < segments; i++)
        {
            int next = (i + 1) % segments;
            int in0 = i * 2;
            int out0 = i * 2 + 1;
            int in1 = next * 2;
            int out1 = next * 2 + 1;
            int t = i * 6;
            // Upward-facing (+Y normal) winding
            triangles[t] = in0;
            triangles[t + 1] = in1;
            triangles[t + 2] = out0;
            triangles[t + 3] = out0;
            triangles[t + 4] = in1;
            triangles[t + 5] = out1;
        }
        mesh.vertices = vertices;
        mesh.triangles = triangles;
        mesh.RecalculateNormals();
        mesh.RecalculateBounds();
        return mesh;
    }
}
