using System;
using System.Collections.Generic;
using System.IO;
using Microsoft.ML;
using Microsoft.ML.Vision;
using ImageClassifier.Core;

namespace ImageClassificationDemo;

public class ImageData
{
    public string ImagePath { get; set; } = string.Empty;
    public string Label     { get; set; } = string.Empty;
}

internal class Program
{
    static IEnumerable<ImageData> LoadImagesFromDirectory(string folder)
    {
        foreach (var file in Directory.GetFiles(folder, "*", SearchOption.AllDirectories))
        {
            var ext = Path.GetExtension(file).ToLowerInvariant();
            if (ext != ".jpg" && ext != ".jpeg" && ext != ".png")
                continue;

            yield return new ImageData
            {
                ImagePath = file,
                Label     = Directory.GetParent(file)?.Name ?? string.Empty
            };
        }
    }

    static void Main()
    {
        var mlContext = new MLContext();

        IEnumerable<ImageData> allData = LoadImagesFromDirectory(
            Path.Combine(Environment.CurrentDirectory, "assets", "train"));

        var dataView = mlContext.Data.LoadFromEnumerable(allData);

        var split     = mlContext.Data.TrainTestSplit(dataView, testFraction: 0.2, seed: 42);
        var trainData = split.TrainSet;
        var testData  = split.TestSet;

        var pipeline = mlContext.Transforms.Conversion
            .MapValueToKey(outputColumnName: "LabelAsKey", inputColumnName: "Label")
            .Append(mlContext.Transforms.LoadRawImageBytes(
                outputColumnName: "Image",
                imageFolder: null,
                inputColumnName: "ImagePath"))
            .Append(mlContext.MulticlassClassification.Trainers.ImageClassification(
                new ImageClassificationTrainer.Options
                {
                    FeatureColumnName = "Image",
                    LabelColumnName   = "LabelAsKey",
                    Arch              = ImageClassificationTrainer.Architecture.InceptionV3
                }))
            .Append(mlContext.Transforms.Conversion
                .MapKeyToValue(outputColumnName: "PredictedLabelText", inputColumnName: "PredictedLabel"));

        Console.WriteLine("Обучение модели...");
        var trainedModel = pipeline.Fit(trainData);

        var predictions = trainedModel.Transform(testData);
        var metrics = mlContext.MulticlassClassification.Evaluate(
            predictions,
            labelColumnName: "LabelAsKey",
            predictedLabelColumnName: "PredictedLabel");

        Console.WriteLine($"Точность (MicroAccuracy): {metrics.MicroAccuracy:P2}");
        Console.WriteLine($"Точность (MacroAccuracy): {metrics.MacroAccuracy:P2}");
        Console.WriteLine(metrics.ConfusionMatrix.GetFormattedConfusionTable());

        mlContext.Model.Save(trainedModel, trainData.Schema, "imageClassifier.zip");
        Console.WriteLine("Модель сохранена: imageClassifier.zip");

        string FindImage(string root)
        {
            if (Directory.Exists(root))
            {
                foreach (var f in Directory.EnumerateFiles(root, "*", SearchOption.AllDirectories))
                {
                    var ext = Path.GetExtension(f).ToLowerInvariant();
                    if (ext == ".jpg" || ext == ".jpeg" || ext == ".png")
                        return f;
                }
            }
            return string.Empty;
        }

        var imagePath = FindImage(Path.Combine(Environment.CurrentDirectory, "assets", "test"));
        if (imagePath == string.Empty)
            imagePath = FindImage(Path.Combine(Environment.CurrentDirectory, "assets", "train"));

        if (imagePath != string.Empty)
        {
            using var service = new ImagePredictionService("imageClassifier.zip");
            var prediction = service.Predict(imagePath);

            Console.WriteLine($"Файл: {Path.GetFileName(imagePath)}");
            Console.WriteLine($"Модель думает, что это: {prediction.PredictedLabelText}");
        }
        else
        {
            Console.WriteLine("Нет ни одного jpg/png в assets — положите картинки в assets/train/{food,toy,appliance}");
        }
    }
}