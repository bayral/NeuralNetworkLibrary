using MathNet.Numerics.LinearAlgebra;
using System.Text;
using System.IO;
using System.Collections.Generic;
using System.Linq;

namespace NeuralNetworkLibrary
{
    using mnMatrix = Matrix<double>;

    /// <summary>
    /// Classe utilitaire pour la visualisation des données (images) à partir des matrices X et y.
    /// Nécessite une conversion des données d'image brutes (64x64 aplaties en 4096) vers un format Base64 PNG.
    /// </summary>
    public static class DataVisualizer
    {
        // Supposons une dimension d'image de 64x64
        private const int ImageSize = 64;
        private const int ImageDimensions = ImageSize * ImageSize;

        /// <summary>
        /// Génère une chaîne Base64 représentant une image PNG en niveaux de gris à partir d'un vecteur de pixels normalisés.
        /// ATTENTION: Cette implémentation est simplifiée et suppose que vous disposez d'une méthode pour convertir
        /// un tableau de pixels en un format d'image (comme PNG) et encoder ce résultat en Base64.
        /// Pour un environnement C# classique, cela nécessiterait System.Drawing ou ImageSharp.
        /// Ici, nous générons un SVG ou utilisons une image placeholder si le contexte ne supporte pas l'encodage PNG.
        /// </summary>
        /// <param name="pixelVector">Vecteur colonne (4096x1) des pixels normalisés (0 à 1).</param>
        /// <returns>Une chaîne de données SVG/Base64 pour l'affichage.</returns>
        public static string GenerateBase64Image(mnMatrix pixelVector)
        {
            if (pixelVector.RowCount != ImageDimensions || pixelVector.ColumnCount != 1)
            {
                // Retourne un SVG de remplacement si le format n'est pas bon.
                return $@"data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='{ImageSize}' height='{ImageSize}'>
                    <rect width='100%' height='100%' fill='#cccccc'/>
                    <text x='50%' y='50%' dominant-baseline='middle' text-anchor='middle' font-size='10' fill='#000000'>Format Error</text>
                    </svg>";
            }

            // --- Implémentation simplifiée en utilisant SVG pour la visualisation ---
            // Le SVG est simple à générer sans dépendances externes complexes comme System.Drawing/ImageSharp.
            // Il simule une image en niveaux de gris en dessinant les pixels sous forme de petits rectangles.

            StringBuilder svgBuilder = new StringBuilder();
            svgBuilder.AppendLine($"<svg xmlns='http://www.w3.org/2000/svg' width='{ImageSize}' height='{ImageSize}' viewBox='0 0 {ImageSize} {ImageSize}'>");

            for (int r = 0; r < ImageSize; r++)
            {
                for (int c = 0; c < ImageSize; c++)
                {
                    int index = r * ImageSize + c;
                    double pixelValue = pixelVector[index, 0];

                    // Convertir la valeur normalisée (0 à 1) en valeur de gris (0 à 255)
                    int grayValue = (int)(pixelValue * 255);
                    string hexColor = $"#{grayValue:X2}{grayValue:X2}{grayValue:X2}";

                    // Dessiner le pixel (c=x, r=y)
                    svgBuilder.AppendLine($"<rect x='{c}' y='{r}' width='1' height='1' fill='{hexColor}'/>");
                }
            }
            svgBuilder.AppendLine("</svg>");

            // Encoder le SVG en Base64
            string svgString = svgBuilder.ToString();
            byte[] svgBytes = Encoding.UTF8.GetBytes(svgString);
            string base64 = Convert.ToBase64String(svgBytes);

            return $"data:image/svg+xml;base64,{base64}";
        }

        /// <summary>
        /// Génère un document Markdown avec une grille d'images.
        /// </summary>
        /// <param name="X">Matrice d'entrée (images).</param>
        /// <param name="y">Matrice des labels (classifications).</param>
        /// <param name="title">Titre de la section.</param>
        /// <param name="count">Nombre d'images à afficher.</param>
        /// <param name="cols">Nombre de colonnes dans la grille.</param>
        /// <returns>Contenu Markdown.</returns>
        public static string GenerateImageGridMarkdown(mnMatrix X, mnMatrix y, mnMatrix predictions, string title, int count, int cols)
        {
            StringBuilder mdBuilder = new StringBuilder();
            mdBuilder.AppendLine($"## {title}");
            mdBuilder.AppendLine();

            int rows = (int)Math.Ceiling((double)count / cols);

            mdBuilder.AppendLine("<div style=\"display: grid; grid-template-columns: repeat(" + cols + ", 1fr); gap: 10px; text-align: center;\">");

            for (int i = 0; i < Math.Min(count, X.ColumnCount); i++)
            {
                mnMatrix pixelVector = X.Column(i).ToColumnMatrix();
                double label = y[0, i]; // Supposons y est de dimension (1, m)

                string base64Image = GenerateBase64Image(pixelVector);
                string labelText = label > 0.5 ? "Chien" : "Chat";
                string predictionText = predictions != null ? (predictions[0, i] > 0.5 ? "Chien" : "Chat") : "N/A";
                labelText += predictions != null ? $" (Pred: {predictionText})" : "";

                mdBuilder.AppendLine("<div style=\"border: 1px solid #ccc; padding: 5px; border-radius: 5px;\">");
                mdBuilder.AppendLine($"<img src=\"{base64Image}\" alt=\"Image {i}\" style=\"width: 100px; height: 100px; image-rendering: pixelated; border: 1px solid #000;\"/>");
                mdBuilder.AppendLine($"<p style=\"margin-top: 5px; font-weight: bold;\">Label: {labelText}</p>");
                mdBuilder.AppendLine("</div>");
            }

            mdBuilder.AppendLine("</div>");
            return mdBuilder.ToString();
        }
    }
}
