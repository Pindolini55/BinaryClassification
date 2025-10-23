using OpenCvSharp;

namespace BinaryClassification.Modules;

public static class ImageModule
{
    public static List<(string path, string cls)> LoadFromFolders(string root)
    {
        // Struktura: root/<class>/*.jpg
        var list = new List<(string, string)>();
        foreach (var dir in Directory.GetDirectories(root))
        {
            var cls = Path.GetFileName(dir);
            foreach (var img in Directory.EnumerateFiles(dir, "*.*", SearchOption.TopDirectoryOnly)
                     .Where(p => p.EndsWith(".jpg", true, null) || p.EndsWith(".png", true, null)))
            {
                list.Add((img, cls));
            }
        }
        return list;
    }

    public static List<(string cls, int count)> CountPerClass(IEnumerable<(string path, string cls)> items)
        => items.GroupBy(x => x.cls).Select(g => (g.Key, g.Count())).OrderBy(g => g.Key).ToList();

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

    // Augmentacje: rotacja, skala, translacja, zmiana koloru, szum Gaussa
    public static void AugmentTo(string outRoot, IEnumerable<(string path, string cls)> items, int timesPerImage = 2)
    {
        Directory.CreateDirectory(outRoot);
        foreach (var (path, cls) in items)
        {
            using var src = Cv2.ImRead(path, ImreadModes.Color);
            var classDir = Path.Combine(outRoot, cls);
            Directory.CreateDirectory(classDir);

            // zapisz oryginał (opcjonalnie)
            var baseName = Path.GetFileNameWithoutExtension(path);

            for (int i = 0; i < timesPerImage; i++)
            {
                using var aug = src.Clone();

                // rotacja
                double angle = Random.Shared.Next(-20, 21);
                var center = new Point2f(aug.Width / 2f, aug.Height / 2f);
                var rotMat = Cv2.GetRotationMatrix2D(center, angle, 1.0);
                Cv2.WarpAffine(aug, aug, rotMat, new Size(aug.Width, aug.Height), InterpolationFlags.Linear, BorderTypes.Reflect101);

                // skala + translacja
                double scale = 0.9 + Random.Shared.NextDouble() * 0.3; // 0.9..1.2
                var scaled = new Mat();
                Cv2.Resize(aug, scaled, new Size(), scale, scale, InterpolationFlags.Linear);
                var canvas = new Mat(src.Size(), MatType.CV_8UC3, Scalar.All(0));
                int dx = Random.Shared.Next(-(scaled.Width - src.Width) / 2, (scaled.Width - src.Width) / 2 + 1);
                int dy = Random.Shared.Next(-(scaled.Height - src.Height) / 2, (scaled.Height - src.Height) / 2 + 1);
                var roi = new Rect(Math.Max(0, dx), Math.Max(0, dy),
                                   Math.Min(canvas.Width, scaled.Width), Math.Min(canvas.Height, scaled.Height));
                scaled[roi].CopyTo(canvas[new Rect(0, 0, roi.Width, roi.Height)]);
                canvas.CopyTo(aug);

                // kolor (HSV jitter)
                Cv2.CvtColor(aug, aug, ColorConversionCodes.BGR2HSV);

                var hsvChannels = Cv2.Split(aug); // H=0, S=1, V=2 (każdy Mat 8-bit 1-kanał)
                int deltaS = Random.Shared.Next(-10, 11);
                int deltaV = Random.Shared.Next(-15, 16);

                // modyfikujemy kanał S
                if (deltaS >= 0)
                    Cv2.Add(hsvChannels[1], new Scalar(deltaS), hsvChannels[1]);
                else
                    Cv2.Subtract(hsvChannels[1], new Scalar(-deltaS), hsvChannels[1]);

                // modyfikujemy kanał V
                if (deltaV >= 0)
                    Cv2.Add(hsvChannels[2], new Scalar(deltaV), hsvChannels[2]);
                else
                    Cv2.Subtract(hsvChannels[2], new Scalar(-deltaV), hsvChannels[2]);

                Cv2.Merge(hsvChannels, aug);
                foreach (var ch in hsvChannels) ch.Dispose(); // (opcjonalnie) posprzątaj alokacje

                Cv2.CvtColor(aug, aug, ColorConversionCodes.HSV2BGR);

                // szum Gaussa
                var noise = new Mat(aug.Size(), MatType.CV_8SC3);
                Cv2.Randn(noise, 0, 10);
                var aug32 = new Mat();
                aug.ConvertTo(aug32, MatType.CV_16SC3);
                Cv2.Add(aug32, noise, aug32);
                aug32.ConvertTo(aug, MatType.CV_8UC3);

                var outPath = Path.Combine(classDir, $"{baseName}_aug{i}.jpg");
                Cv2.ImWrite(outPath, aug);
            }
        }
    }
}
