namespace BinaryClassification.Data;

public sealed class TextRecord
{
    public string Text { get; set; } = "";
    // Klasa binarna: 0/1 (np. neg/pos, ham/spam)
    public bool Label { get; set; }
}
