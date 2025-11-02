using MathNet.Numerics.LinearAlgebra;
using System.Runtime.InteropServices;

namespace CatAndDogNeuralNetwork
{
    using NeuralNetworkLibrary;
    using ScottPlot.TickGenerators.TimeUnits;
    using Spectre.Console;
    using System;
    using System.Collections.Generic;
    using System.IO;
    // Utilisation des alias pour simplifier les types Math.NET
    using mnMatrix = Matrix<double>;
    using mnVector = Vector<double>;
    internal class Program
    {
        static void Main(string[] args)
        {
            Console.WriteLine("Démarrage du chargement des données HDF5...");

            try
            {
                // 1. Chargement des données
                var (X_train, y_train, X_test, y_test) = Hdf5Loader.LoadData_feature_sample();

                Console.WriteLine("------------------------------------------");
                Console.WriteLine("Chargement des données HDF5 réussi !");
                
              

                // Vérification des dimensions après l'aplanissement
                Console.WriteLine($"X_train.Shape : ({X_train.RowCount}, {X_train.ColumnCount})");
                Console.WriteLine($"y_train.Shape : ({y_train.RowCount}, {y_train.ColumnCount})");
                Console.WriteLine($"X_test.Shape  : ({X_test.RowCount}, {X_test.ColumnCount})");
                Console.WriteLine($"y_test.Shape  : ({y_test.RowCount}, {y_test.ColumnCount})");
                Console.WriteLine("------------------------------------------");

              

                // Initialisation du réseau de neurones
                int n_features = X_train.RowCount; // 4096 features (lignes)
                int n_output = y_train.RowCount;   // 1 sortie (lignes)
                int n_hidden = 64; // Nombre de neurones dans la couche cachée
                int n_iterations = 200;
                double learning_rate = 0.001;
                double lambda = 0.045;
                double dropoutRate = 0.35;
                WeightInitType initType = WeightInitType.Xavier;
                ActivationType hiddenActivation = ActivationType.ReLU;
                ActivationType outputActivation = ActivationType.Sigmoid;
                OptimizerType optimizerType = OptimizerType.Adam;
                List<int> dimensions = new List<int>() { n_features, n_hidden,  n_output }; 
                long nbParamters = dimensions.Zip(dimensions.Skip(1), (a, b) => a * b).Sum(); // Nombre total de paramètres (W uniquement)

                var NN = new NeuralNetworkNLayersNormalised(dimensions,
                    initType: initType,
                    hiddenActivation: hiddenActivation,
                    outputActivation: outputActivation,
                    optimizerType: optimizerType,
                    learningRate: learning_rate,
                    lambda: lambda,
                    dropoutRate:dropoutRate);

                Console.WriteLine("Paramètres d'Initialisation du Réseau");
                Console.WriteLine("---------------------------------------------");
                Console.WriteLine($"Dimensions du Réseau (Entrée, Cachée, Sortie): {string.Join(" -> ", dimensions)}");
                Console.WriteLine($"Nombre Total de Paramètres (W uniquement):     {nbParamters:N0}");
                Console.WriteLine($"Nombre d'epocs : {n_iterations}");
                Console.WriteLine($"Type d'Initialisation des Poids:             {initType}");
                Console.WriteLine($"Activation des Couches Cachées:              {hiddenActivation}");
                Console.WriteLine($"Activation de la Couche de Sortie:           {outputActivation}");
                Console.WriteLine($"Optimiseur Utilisé:                          {optimizerType}");
                Console.WriteLine($"Taux d'Apprentissage Initial (Learning Rate): {learning_rate:F5}");
                Console.WriteLine($"Coefficient de Régularisation (Lambda L2):   {lambda}");
                Console.WriteLine($"Taux de Dropout (Dropout Rate):              {dropoutRate:P2}");
                Console.WriteLine("---------------------------------------------");

                List<double> lossHistory = [];
                List<double> accuracyHistory = [];
                List<double> accuracyHistoryTest = [];

                AnsiConsole.Progress()
                    .AutoClear(false)
                    .HideCompleted(false)
                    .Columns(new ProgressColumn[]
                    {
                            new TaskDescriptionColumn(), // Description de la tâche
                            new ProgressBarColumn(),     // Barre de progression
                            new PercentageColumn(),      // Pourcentage
                            new RemainingTimeColumn(),   // Temps restant
                            new SpinnerColumn(),         // Spinner animé
                    })
                    .Start(ctx =>
                    {
                        // Le code du perceptron (entraînement, prédictions) commence ici :
                        Console.WriteLine("--- Démarrage de l'entraînement du Réseau de neurones ---");

                        var task = ctx.AddTask("Entraînement du Réseau de neurones...", maxValue: 100);
                        task.StartTask();
                        NN.TrainProgress = (percent, message) =>
                        {
                            task.Value(percent);
                            task.Description = message;
                        };

                        // 2. Entraînement de l'instance
                        (lossHistory, accuracyHistory) = NN.TrainByMiniLot(X_train, y_train, n_iter: n_iterations);
                        
                        task.StopTask();
                    });

                Console.WriteLine("\n--- Entraînement terminé ---");
                Console.WriteLine($"Perte Finale: {lossHistory[^1]:F5}"); // ^1 est le dernier élément en C# 8+
                Console.WriteLine($"Précision Finale: {accuracyHistory[^1]:P2}");

                Console.WriteLine("--- Début des prédictions ---");
                // Prédictions sur les données de test
                (mnMatrix predictions, mnMatrix confidence) = NN.Predict(X_test, 0.5, isTraining: false);

                double min_value = confidence.Enumerate().Min();
                double max_value = confidence.Enumerate().Max();

                // Affichage dans la fenêtre de sortie/console de débogage
                // Utilisez Debug.WriteLine pour éviter d'interrompre le flux normal de l'application.
                Console.WriteLine($"[confidence] Min: {min_value:F8} | Max: {max_value:F8}");

                int m = X_test.ColumnCount; // Nombre d'échantillons de test
                int countClass1 = (int)predictions.Enumerate().Sum();

                // Calculer le nombre de la Classe 0
                int countClass0 = m - countClass1;

                Console.WriteLine($"[repartiton] 0: {countClass0} | 1: {countClass1}");

                // Calcul de l'accuracy, en comparant la matrice (m, 1) prédite
                // avec la matrice y originale (m, 1)
                double currentAccuracy = Utility.CalculateAccuracyColumns(predictions, y_test);
                Console.WriteLine($"Précision sur le jeu de prediction: {currentAccuracy:P2}");


                Console.WriteLine("--- Prédictions terminées ---");
                
                Console.WriteLine("\n--- Génération du graphique ---");
                string plotFileName = "training_history.png";

                try
                {
                    // 1. Création de l'objet Plot
                    var plot = PlottingHelper.CreateTrainingHistoryPlot(
                        lossHistory,
                        accuracyHistory,
                        "Historique d'Entraînement (Log Loss & Accuracy)"
                    );

                    // 2. Sauvegarde du graphique au format PNG
                    plot.SavePng(plotFileName, 800, 500);

                    Console.WriteLine($"Graphique sauvegardé sous : {plotFileName}");
                }
                catch (Exception ex)
                {
                    Console.WriteLine($"Erreur lors de la création du graphique : {ex.Message}");
                    Console.WriteLine("Assurez-vous que le package ScottPlot.WinForms ou ScottPlot.WPF (pour l'interface) OU ScottPlot.Image (pour la sauvegarde PNG seule) est correctement installé.");
                }

                // reation du fichier markdown de visualisation
                string markdownFileName = "prediction_samples.md";

               // Générer le contenu Markdown pour les images d'entraînement (5x2)
                string trainImagesMd = DataVisualizer.GenerateImageGridMarkdown(X_train, y_train,null, "Jeu d'Entraînement (10 premières images)", 10, 5);

                // 2. Générer le contenu Markdown pour les images de test (5x2)
                string testImagesMd = DataVisualizer.GenerateImageGridMarkdown(X_test, y_test, predictions,  "Jeu de Test (10 premières images)", 10, 5);

                // 3. Combiner le tout (à adapter si vous générez un fichier)
                string fullMarkdownContent = $"# Aperçu des Données d'Entraînement et de Test\n\n{trainImagesMd}\n\n{testImagesMd}";
                // 4. Sauvegarder dans un fichier .md
                File.WriteAllText(markdownFileName, fullMarkdownContent);

                Console.WriteLine($"Fichier Markdown de visualisation généré : {markdownFileName}");
                }
            catch (FileNotFoundException ex)
            {
                Console.WriteLine($"ERREUR FATALE: {ex.Message}");
                Console.WriteLine("Assurez-vous que les fichiers 'trainset.hdf5' et 'testset.hdf5' sont dans un dossier 'datasets' à la racine de l'application.");
            }
            catch (Exception ex)
            {
                Console.WriteLine($"Une erreur inattendue est survenue: {ex.Message}");
            }

            Console.WriteLine("\nAppuyez sur une touche pour terminer...");
            Console.ReadKey();

        }


    }
}
