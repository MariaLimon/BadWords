using Microsoft.ML;
using Microsoft.ML.Data;
using System;
using System.Collections.Generic;
using System.Data.SQLite;
using System.IO;
// Clases para los datos
public class CommentData
{
    public string Text { get; set; } = "";
    public float Label { get; set; }
}
public class CommentPrediction
{
    [ColumnName("Score")]
    public float Score;
}
class Program
{
    static string modelPath = "Model/modelo.zip";
    static string dbPath = "Data/badwords_train.db";
    static void Main(string[] args)
    {

        var mlContext = new MLContext();
        var data = LoadDataFromSQLite(dbPath);
        IDataView trainingData = mlContext.Data.LoadFromEnumerable(data);
        var pipeline = mlContext.Transforms.Text.FeaturizeText("Features",
        nameof(CommentData.Text))
        .Append(mlContext.Regression.Trainers.Sdca(labelColumnName: "Label"));
        var model = pipeline.Fit(trainingData);
        mlContext.Model.Save(model, trainingData.Schema, modelPath);
        Console.WriteLine("Modelo entrenado y guardado.");
        var predictor = mlContext.Model.CreatePredictionEngine<CommentData,
        CommentPrediction>(model);
        var testComments = new List<string>
{
"Esto es una mierda",
"Very good work",
"What the hell is this",
"Muchas gracias"
};
        foreach (var comment in testComments)
        {
            var prediction = predictor.Predict(new CommentData { Text = comment });
            Console.WriteLine($"Texto: {comment} | Score: {prediction.Score} | {(prediction.Score >
            0.5 ? "Malas palabras" : "Limpio")}");
        }
    }
    static List<CommentData> LoadDataFromSQLite(string dbPath)
    {
        var comments = new List<CommentData>();
        using var conn = new SQLiteConnection($"Data Source={dbPath};Version=3;");
        conn.Open();
        var cmd = new SQLiteCommand("SELECT Text, Label FROM Comments", conn);
        using var reader = cmd.ExecuteReader();
        while (reader.Read())
        {
            comments.Add(new CommentData
            {

                Text = reader.GetString(0),
                Label = reader.GetInt32(1)
            });
        }
        return comments;
    }
}