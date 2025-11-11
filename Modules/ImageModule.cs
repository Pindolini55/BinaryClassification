using OpenCvSharp;

namespace BinaryClassification.Modules;

public static class ImageModule
{
    public static List<(string path, string cls)> LoadFromFolders(string root)
    {
        var list = new List<(string, string)>();
        if (!Directory.Exists(root))
            return list;

        foreach (var dir in Directory.GetDirectories(root))
        {
            var cls = Path.GetFileName(dir);
            foreach (var img in Directory.EnumerateFiles(dir, "*.*", SearchOption.TopDirectoryOnly)
                     .Where(p => p.EndsWith(".jpg", true, null) || p.EndsWith(".jpeg", true, null) || p.EndsWith(".png", true, null)))
            {
                list.Add((img, cls));
            }
        }
        return list;
    }

    public static List<(string cls, int count)> CountPerClass(IEnumerable<(string path, string cls)> items)
        => items.GroupBy(x => x.cls)
                .Select(g => (g.Key, g.Count()))
                .OrderBy(g => g.Key)
                .ToList();

    public static bool IsReadable(string path)
    {
        try
        {
            using var mat = Cv2.ImRead(path, ImreadModes.Color);
            return !mat.Empty();
        }
        catch { return false; }
    }

    public static IEnumerable<(string path, string cls)> Clean(IEnumerable<(string path, string cls)> items)
        => items.Where(x => IsReadable(x.path));

    public static (List<(string path, string cls)> Cleaned, int Removed) CleanWithReport(IEnumerable<(string path, string cls)> items)
    {
        var cleaned = new List<(string path, string cls)>();
        int removed = 0;
        foreach (var it in items)
        {
            if (IsReadable(it.path)) cleaned.Add(it);
            else removed++;
        }
        return (cleaned, removed);
    }

    // ========== Augmentacja ==========

    /// <summary>
    /// Wkleja srcImg do canvas z ofsetem, automatycznie przycina do granic kanwy (brak ROI out-of-range).
    /// </summary>
    private static void PasteWithOffset(Mat srcImg, Mat canvas, int offsetX, int offsetY)
    {
        var dstRect = new Rect(offsetX, offsetY, srcImg.Width, srcImg.Height);
        var canvasRect = new Rect(0, 0, canvas.Width, canvas.Height);

        var inter = Rect.Intersect(dstRect, canvasRect);
        if (inter.Width <= 0 || inter.Height <= 0)
            return;

        var srcRect = new Rect(inter.X - dstRect.X, inter.Y - dstRect.Y, inter.Width, inter.Height);

        srcImg[srcRect].CopyTo(canvas[inter]);
    }

    /// <summary>
    /// Jednorazowa augmentacja: rotacja, skala+translacja, HSV jitter, szum Gaussa.
    /// Bezpieczna dla scale < 1 i > 1 oraz dla dowolnych offsetów.
    /// </summary>
    private static Mat AugmentOnce(Mat src)
    {
        var aug = src.Clone();

        // 1) Rotacja
        double angle = Random.Shared.Next(-20, 21);
        var center = new Point2f(aug.Width / 2f, aug.Height / 2f);
        using (var rotMat = Cv2.GetRotationMatrix2D(center, angle, 1.0))
            Cv2.WarpAffine(aug, aug, rotMat, new Size(aug.Width, aug.Height),
                InterpolationFlags.Linear, BorderTypes.Reflect101);

        // 2) Skala + translacja (pancernie)
        double scale = 0.9 + Random.Shared.NextDouble() * 0.3; // 0.9..1.2
        using var scaled = new Mat();
        Cv2.Resize(aug, scaled, new Size(), scale, scale, InterpolationFlags.Linear);

        using var canvas = new Mat(src.Size(), MatType.CV_8UC3, Scalar.All(0));

        int minOffsetX = -scaled.Width + 1;
        int maxOffsetX = canvas.Width - 1;
        int minOffsetY = -scaled.Height + 1;
        int maxOffsetY = canvas.Height - 1;

        int offsetX = (maxOffsetX <= minOffsetX) ? 0 : Random.Shared.Next(minOffsetX, maxOffsetX + 1);
        int offsetY = (maxOffsetY <= minOffsetY) ? 0 : Random.Shared.Next(minOffsetY, maxOffsetY + 1);

        PasteWithOffset(scaled, canvas, offsetX, offsetY);
        canvas.CopyTo(aug);

        // 3) HSV jitter (S i V) z saturacją 0..255
        Cv2.CvtColor(aug, aug, ColorConversionCodes.BGR2HSV);
        var hsv = Cv2.Split(aug);
        int deltaS = Random.Shared.Next(-10, 11);
        int deltaV = Random.Shared.Next(-15, 16);
        if (deltaS >= 0) Cv2.Add(hsv[1], new Scalar(deltaS), hsv[1]); else Cv2.Subtract(hsv[1], new Scalar(-deltaS), hsv[1]);
        if (deltaV >= 0) Cv2.Add(hsv[2], new Scalar(deltaV), hsv[2]); else Cv2.Subtract(hsv[2], new Scalar(-deltaV), hsv[2]);
        Cv2.Merge(hsv, aug);
        foreach (var h in hsv) h.Dispose();
        Cv2.CvtColor(aug, aug, ColorConversionCodes.HSV2BGR);

        // 4) Szum Gaussa (na 16 bitach → powrót do 8 bit)
        using var noise = new Mat(aug.Size(), MatType.CV_16SC3);
        Cv2.Randn(noise, 0, 10);
        using var aug16 = new Mat();
        aug.ConvertTo(aug16, MatType.CV_16SC3);
        Cv2.Add(aug16, noise, aug16);
        aug16.ConvertTo(aug, MatType.CV_8UC3);

        return aug;
    }

    /// <summary>
    /// Augmentuje wszystkie obrazy do outRoot (z zachowaniem klas) – timesPerImage wariantów na obraz.
    /// </summary>
    public static void AugmentTo(string outRoot, IEnumerable<(string path, string cls)> items, int timesPerImage = 2)
    {
        Directory.CreateDirectory(outRoot);

        foreach (var (path, cls) in items)
        {
            using var src = Cv2.ImRead(path, ImreadModes.Color);
            if (src.Empty()) continue;

            var classDir = Path.Combine(outRoot, cls);
            Directory.CreateDirectory(classDir);

            var baseName = Path.GetFileNameWithoutExtension(path);

            for (int i = 0; i < timesPerImage; i++)
            {
                using var aug = AugmentOnce(src);
                var outPath = Path.Combine(classDir, $"{baseName}_aug{i}.jpg");
                Cv2.ImWrite(outPath, aug);
            }
        }
    }

    // ========== Przykłady (oryginał | augmentacja) ==========
    public static void SaveExamplePairs(string outDir, IEnumerable<(string path, string cls)> items, int perClass = 2)
    {
        Directory.CreateDirectory(outDir);
        var byClass = items.GroupBy(i => i.cls);

        foreach (var g in byClass)
        {
            var pick = g.OrderBy(_ => Random.Shared.Next()).Take(perClass);
            foreach (var it in pick)
            {
                using var src = Cv2.ImRead(it.path, ImreadModes.Color);
                if (src.Empty()) continue;

                using var aug = AugmentOnce(src);

                // Ujednolicenie rozmiaru i zapis pary
                Size size = new(256, 256);
                using var srcRes = new Mat(); Cv2.Resize(src, srcRes, size);
                using var augRes = new Mat(); Cv2.Resize(aug, augRes, size);
                using var pair = new Mat();
                Cv2.HConcat(new[] { srcRes, augRes }, pair);

                var name = Path.GetFileNameWithoutExtension(it.path);
                var outPath = Path.Combine(outDir, $"{g.Key}_{name}_pair.jpg");
                pair.SaveImage(outPath);
            }
        }
    }
}
