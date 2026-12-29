using UnityEngine;
using UnityEngine.Rendering;

// Purely visual forward-pointing chevron mounted flat on a Kilobot's top cap,
// indicating which way transform.forward (+Z) points. Built at runtime so no
// prefab or material asset changes are needed, and skipped entirely on headless
// (GraphicsDeviceType.Null) builds so training and eval incur zero overhead.
public static class HeadingIndicator
{
    // True world-unit dimensions (Kilobot cylinder has diameter 3.3 -> radius 1.65,
    // height 2.0 -> top cap at localY = +1.0 relative to cylinder center).
    // Kept strictly inside the 1.65u top cap so the marker always contrasts against
    // the robot's solid body color rather than bleeding onto the arena floor.
    const float Y_OFFSET = 1.04f;
    const float TIP_Z = 1.40f;
    const float WING_X = 0.86f;
    const float WING_Z = -0.76f;
    const float NOTCH_Z = -0.26f;

    static Mesh cachedMesh;
    static Shader cachedShader;

    public static Renderer Attach(GameObject target)
    {
        if (SystemInfo.graphicsDeviceType == GraphicsDeviceType.Null)
        {
            return null;
        }
        Shader shader = GetShader();
        if (shader == null)
        {
            return null;
        }

        GameObject indicator = new GameObject("HeadingIndicator");
        indicator.transform.SetParent(target.transform, false);
        // Counter-scale against the parent's scale so the chevron renders in exact
        // world units regardless of the Kilobot prefab's (3.3, 1, 3.3) scale.
        Vector3 parentScale = target.transform.lossyScale;
        float invX = Mathf.Approximately(parentScale.x, 0f) ? 1f : 1f / parentScale.x;
        float invY = Mathf.Approximately(parentScale.y, 0f) ? 1f : 1f / parentScale.y;
        float invZ = Mathf.Approximately(parentScale.z, 0f) ? 1f : 1f / parentScale.z;
        indicator.transform.localPosition = new Vector3(0f, Y_OFFSET * invY, 0f);
        indicator.transform.localRotation = Quaternion.identity;
        indicator.transform.localScale = new Vector3(invX, invY, invZ);

        MeshFilter mf = indicator.AddComponent<MeshFilter>();
        mf.sharedMesh = GetMesh();

        MeshRenderer mr = indicator.AddComponent<MeshRenderer>();
        mr.shadowCastingMode = ShadowCastingMode.Off;
        mr.receiveShadows = false;
        Material mat = new Material(shader);
        mat.color = PickContrastColor(new Color(0.96f, 0.94f, 0.88f, 1f));
        mr.material = mat;
        return mr;
    }

    // Derives a cohesive high-contrast color from the robot's current body color:
    // dark slate lightly tinted with the body hue on bright states (ivory, gold,
    // amber, green), and crisp warm off-white lightly tinted with the body hue on
    // dark states (deep red).
    public static Color PickContrastColor(Color bodyColor)
    {
        Color lin = bodyColor.linear;
        float lum = 0.2126f * lin.r + 0.7152f * lin.g + 0.0722f * lin.b;
        if (lum < 0.25f)
        {
            return Color.Lerp(bodyColor, new Color(0.98f, 0.97f, 0.94f, 1f), 0.88f);
        }
        return Color.Lerp(bodyColor, new Color(0.06f, 0.07f, 0.09f, 1f), 0.86f);
    }

    static Shader GetShader()
    {
        if (cachedShader == null)
        {
            cachedShader = Shader.Find("Sprites/Default");
            if (cachedShader == null)
            {
                cachedShader = Shader.Find("Unlit/Color");
            }
            if (cachedShader == null)
            {
                Debug.LogError("HeadingIndicator: no compatible unlit shader found " +
                               "(tried Sprites/Default, Unlit/Color); heading indicators disabled.");
            }
        }
        return cachedShader;
    }

    static Mesh GetMesh()
    {
        if (cachedMesh == null)
        {
            cachedMesh = BuildChevronMesh();
        }
        return cachedMesh;
    }

    // Single-sided upward-facing (+Y normal in Unity's left-handed coords) dart/chevron
    // pointing along +Z (transform.forward).
    static Mesh BuildChevronMesh()
    {
        Mesh mesh = new Mesh();
        mesh.name = "HeadingChevron";
        mesh.vertices = new Vector3[]
        {
            new Vector3(0f, 0f, TIP_Z),          // 0: tip (+Z)
            new Vector3(WING_X, 0f, WING_Z),     // 1: right rear wing
            new Vector3(0f, 0f, NOTCH_Z),        // 2: center rear notch
            new Vector3(-WING_X, 0f, WING_Z),    // 3: left rear wing
        };
        mesh.triangles = new int[]
        {
            0, 1, 2,
            0, 2, 3,
        };
        mesh.RecalculateNormals();
        mesh.RecalculateBounds();
        return mesh;
    }
}
