using System.Globalization;
using BinaryClassification.Data;
using CsvHelper;

namespace BinaryClassification.Modules;

public static class NumericModule
{
    // Przykładowe mapowanie symboliczne
    private static readonly Dictionary<string, float> PriceMap = new(StringComparer.OrdinalIgnoreCase)
    {
        ["low"] = 0f,
        ["average"] = 0.25f,
        ["medium"] = 0.5f,
        ["high"] = 0.75f,
        ["very high"] = 1f
    };

    public enum ImputeMode { Mean, RandomInRange }

    public static List<NumericRecord> LoadCsv(string path)
    {
        using var reader = new StreamReader(path);
        using var csv = new CsvReader(reader, CultureInfo.InvariantCulture);
        return csv.GetRecords<NumericRecord>().ToList();
    }

    public static (int missingF3, int outOfRangeF1, int outOfRangeF2) CleanAndImpute(List<NumericRecord> rows,
    (float min, float max)? rangeF1 = null,
    (float min, float max)? rangeF2 = null,
    ImputeMode imputeMode = ImputeMode.Mean)
    {
        int missF3 = 0, oorF1 = 0, oorF2 = 0;

        //foreach (var r in rows)
        //{
        //    Console.WriteLine($"Before: F3={r.Feature3Nullable}");
        //    if (!string.IsNullOrWhiteSpace(r.PriceSymbolic) &&
        //            PriceMap.TryGetValue(r.PriceSymbolic, out var v))
        //        r.Feature3Nullable = v;
        //}

        var f1 = rows.Select(r => (double)r.Feature1).ToArray();
        var f2 = rows.Select(r => (double)r.Feature2).ToArray();
        var f3vals = rows.Select(r => (double)(r.Feature3Nullable ?? double.NaN))
                         .Where(d => !double.IsNaN(d)).ToArray();
        var meanF1 = f1.Average();
        var meanF2 = f2.Average();
        var meanF3 = f3vals.Length > 0 ? f3vals.Average() : 0.0;

        float Rand((float min, float max) rg)
            => (float)(rg.min + Random.Shared.NextDouble() * (rg.max - rg.min));

        foreach (var r in rows)
        {
            if (rangeF1 is not null && (r.Feature1 < rangeF1.Value.min || r.Feature1 > rangeF1.Value.max))
            { oorF1++; r.Feature1 = imputeMode == ImputeMode.Mean ? (float)meanF1 : Rand(rangeF1.Value); }

            if (rangeF2 is not null && (r.Feature2 < rangeF2.Value.min || r.Feature2 > rangeF2.Value.max))
            { oorF2++; r.Feature2 = imputeMode == ImputeMode.Mean ? (float)meanF2 : Rand(rangeF2.Value); }


            if (r.Feature3Nullable is null || double.IsNaN(r.Feature3Nullable.Value))
            { missF3++; r.Feature3Nullable = imputeMode == ImputeMode.Mean ? (float)meanF3 : Rand((0, 1)); }
        }

        return (missF3, oorF1, oorF2);
    }
}
