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

    public static List<NumericRecord> LoadCsv(string path)
    {
        using var reader = new StreamReader(path);
        using var csv = new CsvReader(reader, CultureInfo.InvariantCulture);
        return csv.GetRecords<NumericRecord>().ToList();
    }

    public static void CleanAndImpute(List<NumericRecord> rows,
        (float min, float max)? rangeF1 = null,
        (float min, float max)? rangeF2 = null)
    {
        // Zamiana symbolicznego price → liczba
        foreach (var r in rows)
        {
            if (!string.IsNullOrWhiteSpace(r.PriceSymbolic) && PriceMap.TryGetValue(r.PriceSymbolic, out var v))
                r.Feature3Nullable = v; // np. nadpisujemy Feature3
        }

        // Imputacja braków średnią (możesz dodać tryb losowy z zakresu)
        var f1 = rows.Select(r => (double)r.Feature1).ToArray();
        var f2 = rows.Select(r => (double)r.Feature2).ToArray();
        var f3 = rows.Select(r => (double)(r.Feature3Nullable ?? double.NaN)).Where(d => !double.IsNaN(d)).ToArray();

        var meanF3 = f3.Length > 0 ? f3.Average() : 0.0;

        foreach (var r in rows)
        {
            if (float.IsNaN(r.Feature1) || (rangeF1 is not null && (r.Feature1 < rangeF1.Value.min || r.Feature1 > rangeF1.Value.max)))
                r.Feature1 = (float)f1.Average();

            if (float.IsNaN(r.Feature2) || (rangeF2 is not null && (r.Feature2 < rangeF2.Value.min || r.Feature2 > rangeF2.Value.max)))
                r.Feature2 = (float)f2.Average();

            if (r.Feature3Nullable is null || double.IsNaN(r.Feature3Nullable.Value))
                r.Feature3Nullable = (float)meanF3;
        }
    }
}
