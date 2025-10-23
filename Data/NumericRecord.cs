namespace BinaryClassification.Data;

public sealed class NumericRecord
{
    // Przykład: cechy wejściowe
    public float Feature1 { get; set; }
    public float Feature2 { get; set; }
    public float? Feature3Nullable { get; set; } // z brakami
    public string? PriceSymbolic { get; set; }   // low/average/...

    // Atrybut wyjściowy do klasyfikacji/regresji
    public float Label { get; set; }
}
