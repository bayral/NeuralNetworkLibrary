using MathNet.Numerics;
using MathNet.Numerics.Distributions;
using MathNet.Numerics.Interpolation;
using MathNet.Numerics.LinearAlgebra;
using System;
using System.Diagnostics;
using System.Linq;
using System.Reflection.Metadata;


namespace NeuralNetworkLibrary
{
    // Utilisation des alias pour simplifier les types Math.NET
    using mnMatrix = Matrix<double>;
    using mnVector = Vector<double>;

    /// <summary>
    /// Represents a cache for storing intermediate results during the forward propagation phase of a  neural network
    /// with batch normalization.
    /// </summary>
    /// <remarks>This cache holds the pre-activation values, batch means, batch standard deviations, and 
    /// normalized activations for each layer in the network. It is used to efficiently manage and  retrieve these
    /// values during the forward pass, particularly when batch normalization is applied.</remarks>
    public class NormalizedForwardPropagationCache
    {
        public mnMatrix[] Z; // Z

        public mnMatrix[] Mu;    // Moyenne du batch
        public mnMatrix[] Sigma; // Écart-type du batch
        public mnMatrix[] XNorm; // Z normalisé
        public mnMatrix[] DropoutMask; // Masques de dropout (stockés pour la rétropropagation)

        public NormalizedForwardPropagationCache(int layersCount)
        {
            Z = new mnMatrix[layersCount];
            Mu = new mnMatrix[layersCount];
            Sigma = new mnMatrix[layersCount];
            XNorm = new mnMatrix[layersCount];
            DropoutMask = new mnMatrix[layersCount];
        }
    }

    /// <summary>
    /// Classe Model pour représenter un modèle de réseau de neurones  avec normalisation par batch
    /// </summary>  
    public class NeuralNetworkNLayersNormalised
    {
        public delegate void Progress(int percent, string message);
        public Progress? TrainProgress;

        public mnMatrix[] W { get; private set; }   // Poids (Weights)
        public mnMatrix[] b { get; private set; } // Biais (Bias)  (1, 1)

        public int LayersCount { get; private set; } = 0;// Nombre de couches (L)
        public List<int> Dimensions { get; private set; }  // Dimensions des couches

        public double LearningRate { get; set; } = 0.01; // Taux d'apprentissage
        public double Lambda { get; private set; } // lamba pour le l2 regularization
        public double DropoutRate { get; private set; } // Taux de désactivation (p)

        private mnMatrix[] Gamma; // Paramètres d'échelle (apprenables)
        private mnMatrix[] Beta;  // Paramètres de décalage (apprenables)

        // Variables pour le calcul des moyennes et variances mobiles (inférence)
        private mnMatrix[] MovingMean;
        private mnMatrix[] MovingVariance;

        private readonly WeightInitType InitType; //type d'initialisation des poids
        private readonly ActivationType HiddenActivation;
        private readonly ActivationType OutputActivation;
        private readonly OptimizerType OptimizerType;
        private readonly IOptimizer Optimizer;

        // valeur pour adam
        private const double Beta1 = 0.9;
        private const double Beta2 = 0.999;

        private readonly IActivationFunction[] Activations; // Tableau des stratégies d'activation

        // Epsilon (1e-15) ajouté pour éviter Math.Log(0)
        private const double Epsilon = 1e-15;

        // Momentum pour la mise à jour des moyennes mobiles
        private const double MOMENTUM_BN = 0.9;

        public readonly double Seed = 0;
        private readonly Random Rand = new Random(); // Générateur de nombres aléatoires

        ///<summary>
        /// initialisation du réseau de neurones à N couches
        /// dimensions: [4096, 5, 5, 1] pour un réseau à 3 couches (2 cachées + 1 sortie)
        ///</summary>
        public NeuralNetworkNLayersNormalised(List<int> dimensions,
            WeightInitType initType = WeightInitType.Xavier,
            ActivationType hiddenActivation = ActivationType.ReLU, 
            ActivationType outputActivation = ActivationType.Sigmoid,
            OptimizerType optimizerType = OptimizerType.SGD,
            double learningRate = 0.01, double dropoutRate = 0.5, double seed = 0,
            double lambda = 10e-3) 
        {
            // Le nombre de couches (L) est déterminé par dimensions.Count - 1.
            Dimensions = dimensions;
            LayersCount = dimensions.Count - 1;
            W =  new mnMatrix[LayersCount];
            b = new mnMatrix[LayersCount];
            Activations = new IActivationFunction[LayersCount];
            Beta = new mnMatrix[LayersCount];
            Gamma = new mnMatrix[LayersCount];
            HiddenActivation = hiddenActivation;
            OutputActivation = outputActivation;
            MovingMean = new mnMatrix[LayersCount];
            MovingVariance = new mnMatrix[LayersCount];
            InitType = initType;
            Lambda = lambda;
            LearningRate = learningRate;
            DropoutRate = dropoutRate;
            OptimizerType = optimizerType;

            Optimizer = OptimizerFactory.CreateOptimizer(OptimizerType, learningRate, Beta1, Beta2);

            // Initialiser l'état (V et S) de l'optimiseur avec la structure du réseau
            Optimizer.InitializeState(LayersCount, Dimensions);

            InitializeParameters(initType);
            InitializedActivationFunctions(hiddenActivation, outputActivation);

            Rand = seed != 0 ? new Random((int)seed) : new Random();
            Seed = seed;  
        }


        private NeuralNetworkNLayersNormalised(NeuralNetworkNLayersNormalised Model)
        {
            Dimensions = Model.Dimensions;
            LayersCount = Dimensions.Count - 1;
            Lambda = Model.Lambda;
            InitType = Model.InitType;
            HiddenActivation = Model.HiddenActivation;
            OutputActivation = Model.OutputActivation;
            OptimizerType = Model.OptimizerType;
            Activations = new IActivationFunction[LayersCount];
            MovingMean = new mnMatrix[LayersCount];
            MovingVariance = new mnMatrix[LayersCount];
            Beta = new mnMatrix[LayersCount];
            Gamma = new mnMatrix[LayersCount];
            DropoutRate = Model.DropoutRate;
            LearningRate = Model.LearningRate;

            Optimizer = OptimizerFactory.CreateOptimizer(OptimizerType, LearningRate, Beta1, Beta2);

            // Initialiser l'état (V et S) de l'optimiseur avec la structure du réseau
            Optimizer.InitializeState(LayersCount, Dimensions);

            InitializedActivationFunctions(HiddenActivation, OutputActivation);

            // Allouer la mémoire pour les tableaux, mais les matrices elles-mêmes sont null/non initialisées pour l'instant
            W = new mnMatrix[LayersCount];

            Seed = Model.Seed;
            Rand = Seed != 0 ? new Random((int)Seed) : new Random();
            b = new mnMatrix[LayersCount];
        }

        private void InitializedActivationFunctions(ActivationType hiddenActivation, ActivationType outputActivation)
        {
            // Toutes les couches sauf la dernière utilisent l'activation cachée
            for (int l = 0; l < LayersCount - 1; l++)
            {
                Activations[l] = ActivationFactory.Create(hiddenActivation);
            }

            // La dernière couche (sortie) utilise l'activation de sortie
            if (LayersCount > 0)
            {
                Activations[LayersCount - 1] = ActivationFactory.Create(outputActivation);
            }
        }

        private void InitializeParameters(WeightInitType initType)
        {
            var initializer = WeightInitializerFactory.Create(initType);

            Random rand = new Random();

            for (int l = 0; l < LayersCount; l++)
            {
                int N_prev = Dimensions[l];
                int N_current = Dimensions[l+1];

                // Initialisation de BN uniquement pour les couches cachées
                if (l < LayersCount - 1)
                {
                    // Initialiser gamma à 1 (vecteur colonne de taille n_curr)
                    Gamma[l] = mnMatrix.Build.Dense(N_current, 1, 1.0);

                    // Initialiser beta à 0 (vecteur colonne de taille n_curr)
                    Beta[l] = mnMatrix.Build.Dense(N_current, 1, 0.0);

                    // Initialiser les moyennes et variances mobiles (utilisées en inférence)
                    MovingMean[l] = mnMatrix.Build.Dense(N_current, 1, 0.0);
                    MovingVariance[l] = mnMatrix.Build.Dense(N_current, 1, 1.0);
                }
                // on recupere le limit imposé par la methode choisie
                double limit = initializer.GetLimit(N_prev, N_current);

                // W[l] aura les dimensions N_current x N_prev (ex: W[0] = 5 x 4096)
                // W[l] est une matrice aléatoire uniforme dans [-limit, limit]
                W[l] = mnMatrix.Build.Random(N_current, N_prev).Multiply(limit * 2.0).Subtract(limit); // Multiplie par 2*limit et décale par -limit

                // b[l] aura les dimensions N_current x 1 (ex: b[0] = 5 x 1)
                // Biais initialisé à Zéro
                b[l] = mnMatrix.Build.Dense(N_current, 1, 0.0); // Le biais est généralement initialisé à zéro
            }
        }

        /// <summary>
        /// Crée une copie profonde du modèle pour les opérations de vérification de gradient.
        /// </summary>
        public NeuralNetworkNLayersNormalised Clone()
        {
            // Créer une nouvelle instance sans initialisation aléatoire
            var clone = new NeuralNetworkNLayersNormalised(this);


            // copie profonde des poids et biais
            for (int l = 0; l < this.LayersCount; l++)
            {
                // Copie des fonctions d'activation
                clone.Activations[l] = this.Activations[l];

                // Copie profonde des matrices W et b
                clone.W[l] = this.W[l].Clone(); // Utilise la méthode Clone() de Math.NET
                clone.b[l] = this.b[l].Clone();

                if (l < this.LayersCount - 1)
                {
                    // Ces matrices doivent exister si l < LayersCount - 1
                    clone.Gamma[l] = this.Gamma[l].Clone();
                    clone.Beta[l] = this.Beta[l].Clone();

                    clone.MovingMean[l] = this.MovingMean[l].Clone();
                    clone.MovingVariance[l] = this.MovingVariance[l].Clone();
                }
                else // Couche de sortie (l == LayersCount - 1)
                {
                    // Assurer que les références sont nulles dans le clone aussi
                    clone.Gamma[l] =  null;
                    clone.Beta[l] = null;
                    clone.MovingMean[l] = null;
                    clone.MovingVariance[l] = null;
                }
            }

            return clone;
        }
       

        /// <summary>
        /// Effectue la propagation avant et retourne toutes les activations A et toutes les valeurs Z.
        /// Renvoie un tuple (A, cache_Z) où A est un tableau des activations de chaque couche et cache_Z est un tableau des valeurs Z de chaque couche.
        /// <param name="X"/>: La matrice d'entrée.</param>
        /// <param name="Cache"/> cache pour la back propagation.</param>
        /// </summary>
        public (mnMatrix[] A, NormalizedForwardPropagationCache Cache) Forward_propagation(mnMatrix X, bool isTraining = true)
        {
            mnMatrix[] cA = new mnMatrix[LayersCount];
            NormalizedForwardPropagationCache outCache = new NormalizedForwardPropagationCache(LayersCount);

            // L'entrée de la première couche est X
            mnMatrix A_prev = X;

            for (int layer = 0; layer < LayersCount; layer++)
            {
                // Calcul de Z
                mnMatrix Z = W[layer].Multiply(A_prev);
                mnMatrix Zb;

                if (layer == LayersCount - 1)
{
                    mnMatrix B_broadcasted = mnMatrix.Build.DenseOfColumnVectors(Enumerable.Repeat(b[layer].Column(0), Z.ColumnCount));
                    Zb = Z.Add(B_broadcasted);
                }
                else
                {
                    Zb = Z; // Pas de biais avant BN
                }

                int m = Zb.ColumnCount; // Taille du mini-batch
                double m_inv = 1.0 / m;

                //Application de la Batch Normalization (uniquement si ce n'est PAS la couche de sortie)
                if (layer < LayersCount - 1)
                {
                    // Si ENTRAÎNEMENT
                    if (isTraining)
                    {
                        Zb = NormalizeAndScale_TrainMode(outCache, layer, Zb, m, m_inv);

                    }
                    // Si INFÉRENCE/TEST
                    else
                    {
                        Zb = NormalizeAndScale_PredictMode(layer, Zb);
                    }
                }

                // Application de la fonction d'activation par exemple sigmoïde
                mnMatrix A = Activations[layer].Activate(Zb);

                if (isTraining && layer < LayersCount - 1 && DropoutRate > 0.0)
                {
                    // Création du masque D: Matrice de 0 et de 1, où 1 avec probabilité (1 - DropoutRate)
                    double keep_prob = 1.0 - DropoutRate;

                    // Fonction Map pour générer 0 ou 1
                    mnMatrix D_mask = A.Map(v => Rand.NextDouble() < keep_prob ? 1.0 : 0.0);

                    // Application du masque A = A * D_mask
                    A = A.PointwiseMultiply(D_mask);

                    // Mise à l'échelle inverse A = A / keep_prob (Inverted Dropout)
                    A = A.Divide(keep_prob);

                    // Mise en cache du masque pour la rétropropagation
                    outCache.DropoutMask[layer] = D_mask;
                }

                cA[layer] = A;
                outCache.Z[layer] = Zb;

                // Pour la prochaine couche, X devient A[layer]
                A_prev = cA[layer];
            }

            return (cA, outCache);
        }

        private mnMatrix NormalizeAndScale_PredictMode(int layer, mnMatrix Zb)
        {
            // 1. Récupération des statistiques Stockées (vecteurs colonnes n_l x 1)
            mnMatrix mu = MovingMean[layer];
            mnMatrix sigma_sq = MovingVariance[layer];
            mnMatrix Gamma_vec = Gamma[layer];
            mnMatrix Beta_vec = Beta[layer];

            // Calcul de l'écart-type stocké (vecteur colonne n_l x 1)
            mnMatrix sigma = sigma_sq.Map(s => Math.Sqrt(s + Epsilon));

            int batchSize = Zb.ColumnCount;
            int neuronCount = Zb.RowCount;

            // Nouvelle matrice pour stocker le résultat normalisé et mis à l'échelle
            mnMatrix Z_out = mnMatrix.Build.Dense(neuronCount, batchSize);

            // ITERATION SÛRE : Traiter chaque exemple (colonne) individuellement
            for (int i = 0; i < batchSize; i++)
            {
                // Extraction de l'activation linéaire de l'exemple i (vecteur colonne n_l x 1)
                mnMatrix Z_col = Zb.Column(i).ToColumnMatrix();

                // 1. Centrage : (Z_col - mu)
                mnMatrix Z_centered = Z_col.Subtract(mu);

                // 2. Division par l'écart-type : (Z_col - mu) / sigma
                mnMatrix Z_norm_col = Z_centered.PointwiseDivide(sigma);

                // 3. Scaling et Shifting : Gamma * Z_norm_col + Beta
                mnMatrix Z_tilde_col = Gamma_vec
                    .PointwiseMultiply(Z_norm_col)
                    .Add(Beta_vec);

                // Stockage du résultat dans la colonne de la matrice Z_out
                Z_out.SetColumn(i, Z_tilde_col.Column(0));
            }

            return Z_out;
        }

        /// <summary>
        /// Normaliez in train mode
        /// </summary>
        /// <param name="outCache"></param>
        /// <param name="layer"></param>
        /// <param name="Zb"></param>
        /// <param name="m"></param>
        /// <param name="m_inv"></param>
        /// <returns></returns>
        private mnMatrix NormalizeAndScale_TrainMode(NormalizedForwardPropagationCache outCache, int layer, mnMatrix Zb, int m, double m_inv)
        {
            // Calcul de la moyenne du batch (mu)
            // Créez un vecteur colonne de 1, de taille(m, 1)
            // Cela simule la sommation sur le batch
            mnMatrix vector_ones = mnMatrix.Build.Dense(m, 1, 1.0);

            // Calcul de la somme des lignes via produit matriciel (Zb * vector_ones)
            // Résultat : un vecteur colonne de taille (N_neurons, 1)
            mnMatrix sum_rows = Zb.Multiply(vector_ones);

            // 3. Calcul de la moyenne du batch (mu)
            // Multiplication scalaire du vecteur de sommes par 1/m.
            mnMatrix mu = sum_rows.Multiply(m_inv);

            // Calcul de la variance du batch (sigma_sq)
            mnMatrix Z_centered = Zb.Subtract(mnMatrix.Build.DenseOfColumnVectors(Enumerable.Repeat(mu.Column(0), Zb.ColumnCount)));

            // Terme des carrés centrés : Z_centered ^ 2
            mnMatrix Z_centered_sq = Z_centered.PointwiseMultiply(Z_centered);

            // Calcul de la somme des lignes (somme des carrés) via produit matriciel
            // Résultat : un vecteur colonne de taille (N_neurons, 1)
            mnMatrix sum_sq_rows = Z_centered_sq.Multiply(vector_ones);

            //Calcul de la variance du batch (sigma_sq)
            // Multiplication scalaire du vecteur de sommes par 1/m.
            mnMatrix sigma_sq = sum_sq_rows.Multiply(m_inv);

            // Écart-type (avec epsilon pour la stabilité)
            mnMatrix sigma = sigma_sq.Map(s => Math.Sqrt(s + Epsilon));

            // Normalisation : Z_norm = (Z - mu) / sigma
            mnMatrix Z_norm = Z_centered.PointwiseDivide(mnMatrix.Build.DenseOfColumnVectors(Enumerable.Repeat(sigma.Column(0), Zb.ColumnCount)));

            // Mise à l'échelle et décalage : Z_out = gamma * Z_norm + beta
            mnMatrix gamma_broadcasted = mnMatrix.Build.DenseOfColumnVectors(Enumerable.Repeat(Gamma[layer].Column(0), Zb.ColumnCount));
            mnMatrix beta_broadcasted = mnMatrix.Build.DenseOfColumnVectors(Enumerable.Repeat(Beta[layer].Column(0), Zb.ColumnCount));

            Zb = gamma_broadcasted.PointwiseMultiply(Z_norm).Add(beta_broadcasted);

            // Mise en cache pour la rétropropagation
            outCache.Mu[layer] = mu;
            outCache.Sigma[layer] = sigma;
            outCache.XNorm[layer] = Z_norm;
            // Mise à jour des moving_mean et moving_variance (pour l'inférence)
            // Utiliser une moyenne mobile exponentielle (ex: momentum = 0.9)
            // Mise à jour des moyennes mobiles (Exponential Moving Average - EMA)

            // moving_mean[layer] = MOMENTUM_BN * moving_mean[layer] + (1 - MOMENTUM_BN) * mu
            MovingMean[layer] = MovingMean[layer]
                .Multiply(MOMENTUM_BN)
                .Add(mu.Multiply(1.0 - MOMENTUM_BN));

            // Calculez la variance non biaisée (pour l'EMA)
            double m_unbiased_inv = 1.0 / (m - 1.0);
            mnMatrix sigma_sq_unbiased = sum_sq_rows.Multiply(m_unbiased_inv);

            // moving_variance[layer] = MOMENTUM_BN * moving_variance[layer] + (1 - MOMENTUM_BN) * sigma_sq
            MovingVariance[layer] = MovingVariance[layer]
                .Multiply(MOMENTUM_BN)
                .Add(sigma_sq_unbiased.Multiply(1.0 - MOMENTUM_BN));
            return Zb;
        }


        /// <summary>
        /// Fonction de perte (Log Loss / Cross-Entropy Binaire)
        /// </summary>
        public double LogLoss(mnMatrix A, mnMatrix y)
        {
            int m = y.ColumnCount;
            
            mnMatrix Ones = mnMatrix.Build.Dense(y.RowCount, y.ColumnCount, 1.0);
            mnMatrix OneMinusY = Ones.Subtract(y);
            mnMatrix OneMinusA = Ones.Subtract(A);

            // Calcul du Terme 1: y * log(A)
            var term1 = y.PointwiseMultiply(A.Map(a => Math.Log(a + Epsilon)));

            // Calcul du Terme 2: (1 - y) * log(1 - A)
            var term2 = y.Map(v => 1.0 - v).PointwiseMultiply(A.Map(a => Math.Log(1.0 - a + Epsilon)));

            // La méthode Sum() doit être appelée sur le résultat de l'addition (termes 1 et 2)
            // Additionne les deux matrices (m, 1) puis additionne tous les éléments de la matrice résultante
            var lossMatrix = term1.Add(term2);
            double totalSum = lossMatrix.Enumerate().Sum();

            // Calcul final de la Log Loss
            double logloss = -(1.0 / m) * totalSum;

            // Calcul du terme de régularisation L2 pour la perte totale
            double l2_cost = 0;

            for (int l = 0; l < LayersCount; l++)
            {
                // Somme des carrés des poids (Frobénius)
                l2_cost += W[l].FrobeniusNorm() * W[l].FrobeniusNorm();
            }

            // Terme de régularisation L2 : (Lambda / 2m) * somme(W^2)
            l2_cost = l2_cost * Lambda / (2.0 * m);

            // Perte finale = LogLoss + L2 Cost
            double final_loss = logloss + l2_cost;

            return final_loss;
        }

        /// <summary>
        /// fonction de calcul des gradients par rétropropagation
        /// </summary>
        /// <param name="A"> matrice des Activations</param>
        /// <param name="X"> matrice X</param>
        /// <param name="y">< matrice y/param>
        /// <param name="Z_cache"> matrice Z prcalculées</param>
        /// <returns></returns>
        // --- Calcul des Gradients ---
        // Équivalent de def gradients(A, X, y):
        // Renvoie un tuple (dW, db)
        public (mnMatrix[] dW, mnMatrix[] db, mnMatrix[] dGamma, mnMatrix[] dBeta) Back_propagation(mnMatrix[] A, mnMatrix X, mnMatrix y, NormalizedForwardPropagationCache cache)
        {
            // Le nombre d'exemples (m) est le nombre de colonnes après transposition
            int m = y.ColumnCount;
            double m_inv = 1.0 / m;
            double keep_prob = 1.0 - DropoutRate;

            // Tableaux pour stocker les gradients 
            mnMatrix[] dW = new mnMatrix[LayersCount];
            mnMatrix[] db = new mnMatrix[LayersCount];

            mnMatrix[] dGamma = new mnMatrix[LayersCount - 1];
            mnMatrix[] dBeta = new mnMatrix[LayersCount - 1];

            // Initialisation de dZ pour la couche de sortie (L=2) : dZ[2] = A[2] - y
            mnMatrix lastA = A[LayersCount - 1]; // Dernière activation A[2]
            mnMatrix dZ = lastA.Subtract(y); // dZ représente dZ[l] à chaque étape

            // Boucle sur les couches en sens inverse : de l'indice 1 (Couche 2) à l'indice 0 (Couche 1)
            for (int l_index = LayersCount - 1; l_index >= 0; l_index--)
            {
                // dZ = A - y
                // on utilissera le Z-cache, puisque les valeurs ont déjà été calculées.

                // Détermination de l'activation précédente A[l-1]
                // Si l_index = 0, A_prev = X (A[0]). Sinon, A_prev = A[l_index - 1].
                mnMatrix A_prev = (l_index == 0)
                    ? X
                    : A[l_index - 1];
                
                // --- Rétropropagation du Dropout-- -
                // Si la couche actuelle est une couche cachée (l_index < LayersCount - 1) et que le dropout a été appliqué
                if (l_index < LayersCount - 1 && DropoutRate > 0.0)
                {
                    // 1. Appliquer le masque de la propagation avant : dZ[l] = dZ[l] * D[l]
                    dZ = dZ.PointwiseMultiply(cache.DropoutMask[l_index]);

                    // 2. Mise à l'échelle inverse (pour cohérence avec Inverted Dropout) : dZ[l] = dZ[l] / keep_prob
                    dZ = dZ.Divide(keep_prob);
                }

                // dW est la dérivée de la perte par rapport aux poids.
                // dW[l] = 1 / m * dZ[l] * A[l - 1].T + lambda / m * W[l]

                mnMatrix dW_unregularized = dZ.Multiply(A_prev.Transpose());

                // Ajout de la régularisation L2 :Terme de régularisation : (Lambda / m) * W[l]
                mnMatrix dW_base = dW_unregularized.Multiply(m_inv);
                mnMatrix regularization_term = W[l_index].Multiply(Lambda * m_inv);

                // Gradient final
                dW[l_index] = dW_base.Add(regularization_term);

                // db[l] = 1/m * np.sum(dZ[l], axis=1, keepdims=True)
                db[l_index] = dZ.RowSums().ToColumnMatrix().Multiply(m_inv);

                // 3. Propagation de l'erreur vers la couche précédente (dZ[l-1])
                if (l_index > 0)
                {
                    // W[l] est le poids de la couche actuelle
                    // Propagation de l'erreur : W[l].T * dZ[l]
                    mnMatrix ErrorPropagation = W[l_index].Transpose().Multiply(dZ);

                    // Dérivée de la Sigmoïde : g'(Z[l-1]) = SigmoidDerivativeFromZ(Z[l-1])
                    mnMatrix Z_prev_cache = cache.Z[l_index - 1];
                    //appel de la fonction d'activation dérivée  par exe  sigmoidPrime  
                    mnMatrix ActivationPrime = Activations[l_index - 1].Derivative(Z_prev_cache);

                    // Mise à jour de dZ pour la prochaine itération : dZ[l-1]
                    dZ = ErrorPropagation.PointwiseMultiply(ActivationPrime);

                    //normalisation par batch
                    // Si la couche précédente (l-1) avait un Batch Norm appliqué
                    if (l_index - 1 < LayersCount - 1)
                    {
                        // attention ici l_index-1 est l'indice de la couche BN
                        // Mise à jour de dZ, dGamma et dBeta via la rétropropagation du Batch Norm
                        (dZ, mnMatrix dGammal, mnMatrix dBetal) = UpdateBatchNormParameters(l_index, dZ, cache);

                        // Stockage des gradients de BN (dans les tableaux de la Back_propagation)
                        int l_bn = l_index - 1;
                        dGamma[l_bn] = dGammal;
                        dBeta[l_bn] = dBetal;
                    }
                }

            }
            return (dW, db, dGamma, dBeta);
        }

        /// <summary>
        /// BLOC DE RÉTROPROPAGATION DU BATCH NORM
        /// </summary>
        /// <param name="l_index">Index de la couche suivante (L)</param>
        /// <param name="dZ">Gradient de la perte par rapport à l'entrée de l'activation (Z[L])</param>
        /// <param name="cache">Cache de la propagation avant (Mu, Sigma, Z_norm)</param>
        private (mnMatrix dZ, mnMatrix dGammal, mnMatrix dBetal) UpdateBatchNormParameters(int l_index, mnMatrix dZ, NormalizedForwardPropagationCache cache)
        {
            int l_bn = l_index - 1; // Indice de la couche BN
            int m_batch = dZ.ColumnCount;

            // Fonction locale pour le broadcasting d'un vecteur colonne (N x 1) à travers les colonnes (N x M)
            mnMatrix BroadcastColumnVector(mnMatrix columnVector, int columns)
            {
                return mnMatrix.Build.DenseOfColumnVectors(Enumerable.Repeat(columnVector.Column(0), columns));
            }

            // Récupération des valeurs mises en cache
            mnMatrix Z_norm = cache.XNorm[l_bn];
            mnMatrix sigma = cache.Sigma[l_bn]; // contient sqrt(sigma_sq + epsilon)

            // --- 1. Calcul de dGamma et dBeta (Gradients des paramètres apprenables) ---

            // dGamma[l] = np.sum(dZ * Z_norm, axis=1)
            mnMatrix dGammal = dZ.PointwiseMultiply(Z_norm).RowSums().ToColumnMatrix();

            // dBeta[l] = np.sum(dZ, axis=1)
            mnMatrix dBetal = dZ.RowSums().ToColumnMatrix();

            // --- 2. Préparation de dZ_norm (dérivée de la perte par rapport à Z normalisé) ---
            // dZ_norm = dZ * gamma
            mnMatrix dZ_norm = dZ.PointwiseMultiply(BroadcastColumnVector(Gamma[l_bn], m_batch));

            // --- 3. Calcul du dZ (Gradient de la perte par rapport à Z non normalisé) ---

            mnMatrix sigma_broadcasted = BroadcastColumnVector(sigma, m_batch);

            // Partie 1 du numérateur: Z_norm * sum(dZ_norm * Z_norm) (terme pour la variance)
            mnMatrix sum_dZ_norm_Z_norm = dZ_norm.PointwiseMultiply(Z_norm).RowSums().ToColumnMatrix();
            mnMatrix term_variance = Z_norm.PointwiseMultiply(BroadcastColumnVector(sum_dZ_norm_Z_norm, m_batch));

            // Partie 2 du numérateur: sum(dZ_norm) (terme pour la moyenne)
            mnMatrix sum_dZ_norm = dZ_norm.RowSums().ToColumnMatrix();
            mnMatrix term_mean = BroadcastColumnVector(sum_dZ_norm, m_batch);

            // Partie 3 du numérateur: m * dZ_norm
            mnMatrix term_input = dZ_norm.Multiply(m_batch);

            // Numerator = m*dZ_norm - sum(dZ_norm) - Z_norm * sum(dZ_norm * Z_norm)
            // C'est la formule simplifiée : m*dZ_norm - (terme pour la moyenne) - (terme pour la variance)
            mnMatrix numerator = term_input.Subtract(term_mean).Subtract(term_variance);

            // Denominator = m * sigma
            mnMatrix denominator = sigma_broadcasted.Multiply(m_batch);

            // Le nouveau dZ pour la prochaine étape de la boucle (pour dW[l-1] et db[l-1])
            mnMatrix new_dZ = numerator.PointwiseDivide(denominator);

            return (new_dZ, dGammal, dBetal);
        }

        /// <summary>
        /// --- Mise à jour des paramètres ---
        /// </summary>
        /// <param name="trainingStep">Compteur de pas (training step) pour Adam (t doit commencer à 1)</param>
        /// <param name="dW"></param>
        /// <param name="db"></param>
        /// <param name="dGamma"></param>
        /// <param name="dBeta"></param>
        /// <param name="learningRate"></param>
        public void UpdateParameters(int trainingStep, mnMatrix[] dW, mnMatrix[] db, mnMatrix[] dGamma, mnMatrix[] dBeta)
        {
            //---Mise à jour des paramètres ---
            for (int l_index = 0; l_index < LayersCount; l_index++)
            {
                int layerIndexForOptimizer = l_index + 1;
                // Mise à jour des Poids (W)
                W[l_index] = Optimizer.Update(
                    W[l_index], dW[l_index], layerIndexForOptimizer, trainingStep, OptimizerParameterType.W
                );

                // Mise à jour du Biais (b) - Seulement pour la couche de sortie
                if (l_index == LayersCount - 1)
                {
                    b[l_index] = Optimizer.Update(
                        b[l_index], db[l_index], layerIndexForOptimizer, trainingStep, OptimizerParameterType.b
                    );
                }

                // Mise à jour de Gamma et Beta (uniquement pour les couches avec BN)
                // La BN est appliquée sur les couches cachées, donc jusqu'à LayersCount - 1 inclus.
                if (l_index < LayersCount - 1)
                {
                    Gamma[l_index] = Optimizer.Update(
                         Gamma[l_index], dGamma[l_index], layerIndexForOptimizer, trainingStep, OptimizerParameterType.Gamma
                     );

                    Beta[l_index] = Optimizer.Update(
                        Beta[l_index], dBeta[l_index], layerIndexForOptimizer, trainingStep, OptimizerParameterType.Beta
                    );
                }
            }
        }

        /// <summary>
        /// Mélange aléatoirement les colonnes des matrices X et y de manière synchrone.
        /// C'est l'équivalent du brassage des exemples.
        /// </summary>
        private (mnMatrix X_shuffled, mnMatrix Y_shuffled) ShuffleColumns(mnMatrix X, mnMatrix y)
        {
            int m = X.ColumnCount;
            var indices = Enumerable.Range(0, m).ToArray();

            // Algorithme de brassage Fisher-Yates (Shuffle)
            for (int i = m - 1; i > 0; i--)
            {
                int j = Rand.Next(i + 1);
                (indices[i], indices[j]) = (indices[j], indices[i]);
            }

            // Réordonner X
            var new_X = mnMatrix.Build.Dense(X.RowCount, m);
            for (int col = 0; col < m; col++)
            {
                new_X.SetColumn(col, X.Column(indices[col]));
            }

            // Réordonner Y
            var new_Y = mnMatrix.Build.Dense(y.RowCount, m);
            for (int col = 0; col < m; col++)
            {
                new_Y.SetColumn(col, y.Column(indices[col]));
            }

            return (new_X, new_Y);
        }
        /// <summary>
        /// --- Entraînement du modèle ---
        /// Implémente le Mini-Batch Gradient Descent.
        /// </summary>
        /// <param name="X"> matrice X</param>
        /// <param name="y"> matrice y</param>
        /// <param name="learningRate"> seuil d'apprentissage</param>
        /// <param name="n_iter"> Nombre d'iteration</param>
        /// <returns></returns>
        public (List<double> lossHistory, List<double> accuracyHistory) TrainByMiniLot(mnMatrix X, mnMatrix y, int n_iter = 100)
        {
            List<double> lossHistory = [];
            List<double> accuracyHistory = [];
            int trainingStepCounter = 0; // Compteur global de pas (pour Adam)
            int batch_size = 64; // Taille du mini-lot
            int m_train = X.ColumnCount; // Nombre total d'exemples d'entraînement
            int num_batches = (int)Math.Ceiling((double)m_train / batch_size);

            // --- Calcul de la Perte Baseline  ---
            // C'est la perte si l'on prédisait toujours la probabilité moyenne 'p' de la classe 1 (p = sum(y) / m)
            // J_baseline = - ( p*log(p) + (1-p)*log(1-p) )
            double p_avg = y.Enumerate().Average();
            double baselineLoss = -(p_avg * Math.Log(p_avg + Epsilon) + (1.0 - p_avg) * Math.Log(1.0 - p_avg + Epsilon));

            for (int i = 0; i < n_iter; i++)
            {
                // 1. Mélanger les données au début de chaque époque
                (mnMatrix X_shuffled, mnMatrix Y_shuffled) = ShuffleColumns(X, y);

                for (int j = 0; j < num_batches; j++)
                {
                    // Calculer les indices de début et la taille du mini-lot
                    int start_index = j * batch_size;
                    int current_batch_size = Math.Min(batch_size, m_train - start_index);

                    // Extraire le mini-lot
                    mnMatrix X_batch = X_shuffled.SubMatrix(0, X_shuffled.RowCount, start_index, current_batch_size);
                    mnMatrix Y_batch = Y_shuffled.SubMatrix(0, Y_shuffled.RowCount, start_index, current_batch_size);

                    trainingStepCounter++; // Incrémenter le pas global d'Adam (t)

                    // 2. Propagation avant du Mini-Lot (mode training = met à jour les moyennes mobiles)
                    (mnMatrix[] Activations, NormalizedForwardPropagationCache cache) = Forward_propagation(X_batch, isTraining: true);

                    // 3. Calcul et mise à jour des gradients du Mini-Lot
                    (mnMatrix[] dW, mnMatrix[] db, mnMatrix[] dgamma, mnMatrix[] dbeta) = Back_propagation(Activations, X_batch, Y_batch, cache);

                    // 4. Mise à jour des paramètres 
                    UpdateParameters(trainingStepCounter, dW, db, dgamma, dbeta);
                }

                // 5. Calcul des métriques sur le jeu COMPLET (X, y) après tous les mini-lots de l'époque
                if (i % (n_iter / 10) == 0 || i == n_iter - 1)
                {
                    // Utiliser le mode inférence (isTraining: false) pour des métriques exactes
                    (mnMatrix predictions, mnMatrix LastActivation) = Predict(X, 0.5, isTraining: false);

                    //  ---Calcul et stockage de la perte ---
                    double currentLoss = LogLoss(LastActivation, y);
                    lossHistory.Add(currentLoss);

                    // --- Calcul de la Précision ---
                    double currentAccuracy = Utility.CalculateAccuracyColumns(predictions, y);
                    accuracyHistory.Add(currentAccuracy);

                    // Reporting
                    int m = predictions.ColumnCount;
                    int countClass1 = (int)predictions.Enumerate().Sum();
                    int countClass0 = m - countClass1;

                    if (TrainProgress != null)
                    {
                        int percent = (int)((i + 1) * 100.0 / n_iter);
                        string message = $"Épocs {i + 1}/{n_iter} | Perte: {currentLoss:F5} / {baselineLoss:F5} | Précision: {currentAccuracy:P2} | Répartition 0:{countClass0}, 1:{countClass1}";
                        TrainProgress(percent, message);
                    }
                }
            }

            return (lossHistory, accuracyHistory);
        }

        /// <summary>
        /// --- Entraînement du modèle ---
        /// </summary>
        /// <param name="X"> matrice X</param>
        /// <param name="y"> matrice y</param>
        /// <param name="learningRate"> seuil d'apprentissage</param>
        /// <param name="n_iter"> Nombre d'iteration</param>
        /// <returns></returns>
        public (List<double> lossHistory, List<double> accuracyHistory) Train(mnMatrix X, mnMatrix y, int n_iter = 100)
        {
            List<double> lossHistory = [];
            List<double> accuracyHistory = [];

            for (int i = 0; i < n_iter; i++)
            {

                (mnMatrix[] Activations, NormalizedForwardPropagationCache cache) = Forward_propagation(X);

                // Calcul et mise à jour des gradients
                (mnMatrix[] dW, mnMatrix[] db, mnMatrix[] dgamma, mnMatrix[] dbeta) = Back_propagation(Activations, X, y, cache);

                // Mise à jour des paramètres 
                UpdateParameters(i+1, dW, db, dgamma, dbeta);

                // Calcul des métriques toutes les N itérations
                if (i % (n_iter / 10) == 0 || i == n_iter - 1)
                {
                    //  ---Calcul et stockage de la perte ---
                    var LastActivation = Activations[Activations.Length - 1];
                    double currentLoss = LogLoss(LastActivation, y);
                    lossHistory.Add(currentLoss);

                    // --- Calcul de la Précision ---
                    // Appel de Predict pour obtenir les prédictions binaires (sur X)
                    (mnMatrix predictions, _) = Predict(X, 0.5, isTraining: true);

                    // 3. Calcul de l'accuracy, en comparant la matrice (m, 1) prédite
                    // avec la matrice y originale (m, 1)
                    double currentAccuracy = Utility.CalculateAccuracyColumns(predictions, y);
                    accuracyHistory.Add(currentAccuracy);

                    // Le nombre total d'échantillons (m) est le nombre de colonnes de la matrice (si format (1, m) ou (m, 1) après transposition)
                    // Comme nos labels sont (1, m) après la dernière transposition dans le loader:
                    int m = predictions.ColumnCount; // Assurez-vous d'utiliser la bonne dimension (RowCount ou ColumnCount)

                    // Calculer le nombre de la Classe 1
                    // La méthode Enumerate().Sum() additionne tous les éléments de la matrice.
                    int countClass1 = (int)predictions.Enumerate().Sum();

                    // Calculer le nombre de la Classe 0
                    int countClass0 = m - countClass1;

                    // affichage périodique
                    if (TrainProgress != null)
                    {
                        int percent = (int)((i + 1) * 100.0 / n_iter);
                        string message = $"Épocs {i + 1}/{n_iter} | Perte: {currentLoss:F5} | Précision: {currentAccuracy:P2} | Répartition 0:{countClass0}, 1:{countClass1}";
                        TrainProgress(percent, message);
                    }
                }
            }

            return (lossHistory, accuracyHistory) ; // Retourne l'historique de la perte
        }

        /// <summary>
        /// Effectue la prédiction binaire et retourne le niveau de confiance (activation sigmoïde).
        /// </summary>
        /// <param name="X_test">La matrice des données d'entrée.</param>
        /// <param name="threshold">Le seuil de classification (par défaut à 0.5).</param>
        /// <returns>Un tuple contenant la matrice des prédictions binaires et la matrice de confiance (activation).</returns>
        public (mnMatrix predictions, mnMatrix confidence) Predict(mnMatrix X_test, double threshold = 0.5, bool isTraining =  false)
        {
            // 1. Calcul de l'activation (A)
            (mnMatrix[] Activations, _) = Forward_propagation(X_test, isTraining: isTraining); // C'est le niveau de confiance (probabilité que ce soit la classe 1)
          
            // 2. Prédiction binaire
            var lastA = Activations[Activations.Length - 1];
            mnMatrix predictions = lastA.Map(a => a >= threshold ? 1.0 : 0.0);

            // Retourne les deux matrices
            return (predictions, lastA);
        }

    }
}
