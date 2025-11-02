namespace NeuralNetworkConsoleApp
{
    using MathNet.Numerics;
    using MathNet.Numerics.Distributions;
    using MathNet.Numerics.LinearAlgebra;
    using MathNet.Numerics.Random;
    using System;
    using System.Numerics;

    // Alias pour la matrice double de Math.NET
    using mnMatrix = MathNet.Numerics.LinearAlgebra.Matrix<double>;
    using mnVector = MathNet.Numerics.LinearAlgebra.Vector<double>;

    public class DataGenerator
    {
        private readonly int _nFeatures;
        private readonly int _nCenters;
        private readonly mnVector[] _centerPoints;
        private readonly System.Random _rng;

        public DataGenerator(int nFeatures, int nCenters, int seed = 0)
        {
            this._nFeatures = nFeatures;
            this._nCenters = nCenters;
            this._rng = new System.Random(seed);

            // Plage dans laquelle les centres seront générés (e.g., [-5.0, 5.0])
            double centerMin = -5.0;
            double centerMax = 5.0;
            double centerRange = centerMax - centerMin;

            this._centerPoints = new mnVector[nCenters];

            for (int c = 0; c < nCenters; c++)
            {
                // Création d'un vecteur centre de taille nFeatures
                var center = mnVector.Build.Dense(_nFeatures);

                for (int f = 0; f < _nFeatures; f++)
                {
                    // Chaque coordonnée est générée uniformément dans la plage
                    center[f] = _rng.NextDouble() * centerRange + centerMin;
                }

                this._centerPoints[c] = center;
            }

            // Note: Dans un scénario réel de MakeBlobs, il faudrait vérifier
            // que les centres générés sont suffisamment éloignés, mais nous simplifions ici.
        }


        // NOTE: C# n'a pas d'équivalent direct à make_blobs. 
        // Cette méthode implémente la logique simplifiée pour créer des 'blobs' (nuages de points) 
        // en ajoutant du bruit Gaussien autour de centres prédéfinis.
        public  (mnMatrix X, mnMatrix y) MakeBlobs(int nSamples) 
        {
            // Initialisation des matrices (X et y)
            var X = mnMatrix.Build.Dense(nSamples, _nFeatures);
            var y = mnMatrix.Build.Dense(nSamples, 1);

            int samplesPerCenter = nSamples / _nCenters;

            // Définir la graine aléatoire pour la reproductibilité (Simule random_state=0)
            // Crée une instance standard de System.Random avec la graine 0
            // Utiliser une seule distribution de bruit maintenant, car toutes les features sont informatives
            // On peut ajuster l'écart-type pour contrôler la dispersion
            var normalDist = new Normal(0, 1.0, _rng);

            for (int c = 0; c < _nCenters; c++)
            {
                var centerVector = _centerPoints[c];

                for (int i = 0; i < samplesPerCenter; i++)
                {
                    int rowIndex = c * samplesPerCenter + i;

                    // Le point de donnée est Center + Bruit pour TOUTES les features
                    for (int f = 0; f < _nFeatures; f++)
                    {
                        X[rowIndex, f] = centerVector[f] + normalDist.Sample();
                    }

                    // Définition de l'étiquette (0.0 ou 1.0)
                    y[rowIndex, 0] = (double)c;
                }
            }
            return (X, y);
        }

        /// <summary>
        /// Génère des points aléatoires uniformément répartis dans la région couverte par les centres.
        /// C'est idéal pour tester la frontière de décision du modèle.
        /// </summary>
        /// <param name="numSamples">Le nombre de points à générer.</param>
        /// <returns>Une mnMatrix de dimension (numSamples, 2) contenant les coordonnées des points.</returns>
        /// <summary>
        /// Génère des points aléatoires uniformément répartis dans la région couverte par les centres sur toutes les dimensions.
        /// </summary>
        public mnMatrix GenerateTestPoints(int numSamples)
        {
            var X_test = mnMatrix.Build.Dense(numSamples, _nFeatures);

            // 1. Déterminer les min/max couverts par vos centres sur toutes les dimensions.
            // Cette étape est plus robuste que de coder en dur les valeurs.
            double x_min_global = _centerPoints.Min(v => v.Min()) - 2.0;
            double x_max_global = _centerPoints.Max(v => v.Max()) + 2.0;
            double range_global = x_max_global - x_min_global;

            // Définir la distribution uniforme pour la génération
            // Math.NET propose la classe Uniform, mais ici un simple Random.NextDouble suffit.
            // var uniformDist = new MathNet.Numerics.Distributions.Uniform(x_min_global, x_max_global, _rng);

            for (int i = 0; i < numSamples; i++)
            {
                for (int f = 0; f < _nFeatures; f++)
                {
                    // Génère des coordonnées aléatoires pour chaque feature
                    X_test[i, f] = _rng.NextDouble() * range_global + x_min_global;
                }
            }

            return X_test;
        }

        public (mnMatrix X, mnMatrix y) MakeBlobsAndDebug(int nSamples)  
        {

            (mnMatrix X, mnMatrix y) = MakeBlobs (nSamples);  

            // 2. Équivalent du print des dimensions
            // Équivalent à: print('dimensions de X: ', X.shape)
            // Équivalent à: print('dimensions de y: ', y.shape)
            Console.WriteLine($"dimensions de X: ({X.RowCount}, {X.ColumnCount})");
            Console.WriteLine($"dimensions de y: ({y.RowCount}, {y.ColumnCount})");
            // L'équivalent de y.reshape(y.shape[0], 1) est déjà géré par la méthode MakeBlobs

            // 3. Équivalent du tracé (plt.scatter)
            Console.WriteLine("\n--- Tracé des données ---");
            Console.WriteLine("La visualisation (plt.scatter) nécessite une librairie de tracé C# (ex: ScottPlot ou OxyPlot).");
            Console.WriteLine("Les données X et y sont maintenant disponibles dans les objets Math.NET Matrix<double>.");

            // Optionnel: Afficher les 5 premières lignes de X pour vérification
            Console.WriteLine("\nPremières 5 lignes de X:");
            for (int i = 0; i < 5; i++)
            {
                Console.WriteLine($"[{X[i, 0]:F2}, {X[i, 1]:F2}] (Label: {y[i, 0]:F0})");
            }

            // Renvoie les deux matrices sous forme de tuple
            return (X, y);
        }
    }
}
