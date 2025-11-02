namespace CatAndDogNeuralNetwork
{
    using MathNet.Numerics.LinearAlgebra;
    using PureHDF;
    using PureHDF.VOL.Native;
    using System;
    using System.Xml.Linq;
    // Alias pour la matrice double de Math.NET
    using mnMatrix = MathNet.Numerics.LinearAlgebra.Matrix<double>;
    using mnVector = MathNet.Numerics.LinearAlgebra.Vector<double>;

    public static class Hdf5Loader
    {
        // Constantes basées sur les données (64x64 = 4096 features)
        private const int ImageRows = 64;
        private const int ImageCols = 64;
        private const int N_Features = ImageRows * ImageCols; // 4096

        public static (mnMatrix X_train, mnMatrix y_train, mnMatrix X_test, mnMatrix y_test) LoadData_feature_sample ()
        {
            (mnMatrix X_train, mnMatrix y_train, mnMatrix X_test, mnMatrix y_test) = LoadData();
            // les donnéees hdf5 doiventent etre transposées car elles sont chargées en (n_features, m_samples)
            var X_train_trans = X_train.Transpose();
            var y_train_trans = y_train.Transpose();
            var X_test_trans = X_test.Transpose();
            var y_test_trans = y_test.Transpose();

            return (X_train_trans, y_train_trans, X_test_trans, y_test_trans);
        }

        /// <summary>
        /// Point d'entrée pour le chargement des données d'entraînement et de test HDF5.
        /// </summary>
        public static (mnMatrix X_train, mnMatrix y_train, mnMatrix X_test, mnMatrix y_test) LoadData()
        {
            // Chargement du fichier d'entraînement
            (mnMatrix X_train, mnMatrix y_train) = LoadFile("datasets/trainset.hdf5", "X_train", "Y_train");

            // Chargement du fichier de test
            (mnMatrix X_test, mnMatrix y_test) = LoadFile("datasets/testset.hdf5", "X_test", "Y_test");

            return (X_train, y_train, X_test, y_test);
        }

        // Méthode pour gérer l'ouverture et la lecture d'un seul fichier
        private static (mnMatrix X, mnMatrix y) LoadFile(
            string filePath,
            string xDatasetName,
            string yDatasetName)
        {
            try
            {
                // Utilisation de H5File.OpenRead pour garantir la fermeture du fichier
                using (NativeFile file = H5File.OpenRead(filePath))
                {
                    // 1. Lecture et aplanissement de la matrice de features (X)
                    mnMatrix X_matrix = ReadFeaturesAndFlatten(file, xDatasetName);

                    // 2. Lecture du vecteur d'étiquettes (Y)
                    mnMatrix y_matrix = ReadLabelsAndConvertToColumn(file, yDatasetName);

                    return (X_matrix, y_matrix);
                }

            }
            catch (Exception ex)
            {
                // Remplacez par le type d'exception spécifique à PureHDF si connu.
                throw new Exception($"Erreur lors du chargement du fichier HDF5 '{filePath}' : {ex.Message}", ex);
            }
        }

        /// <summary>
        /// Lit un dataset 3D (X), le force en double, et l'aplanit en (m, n_features) après avoir forcé la structure 3D.
        /// </summary>
        private static mnMatrix ReadFeaturesAndFlatten(NativeFile file, string datasetPath)
        {
            var dataset = file.Dataset(datasetPath);

            // 1. LECTURE 3D FORCÉE 
            byte[,,] data3D = dataset.Read<byte[,,]>();

            // 2. Détermination des dimensions
            int m = data3D.GetLength(0); // Nombre d'échantillons

            // 3. Création de la matrice finale (m, 4096)
            var flattenedMatrix = mnMatrix.Build.Dense(m, N_Features);

            // 4. APLANISSEMENT ET NORMALISATION (Similaire au reshape Python)
            for (int i = 0; i < m; i++) // Boucle sur les échantillons
            {
                double[] flatVector = new double[N_Features];
                int k = 0; // Index dans le vecteur 1D aplanit

                // Boucles pour aplatir les dimensions 64x64 en 4096
                for (int r = 0; r < ImageRows; r++)
                {
                    for (int c = 0; c < ImageCols; c++)
                    {
                        // Copie de l'élément [i, r, c] dans le vecteur 1D
                        flatVector[k++] = data3D[i, r, c];
                    }
                }

                // 5. Normalisation et insertion dans la matrice Math.NET
                mnVector normalizedVector = mnVector.Build.Dense(flatVector).Divide(255.0);
                flattenedMatrix.SetRow(i, normalizedVector);
            }

            return flattenedMatrix;
        }

        /// <summary>
        /// Lit un dataset 2D (Y), et le mappe en matrice colonne (m, 1).
        /// </summary>
        private static mnMatrix ReadLabelsAndConvertToColumn(NativeFile file, string datasetPath)
        {
            var dataset = file.Dataset(datasetPath);
            double[,] data2D = dataset.Read<double[,]>();

            var matrix = mnMatrix.Build.DenseOfArray(data2D);
           
            return matrix;

        }
    }
}
