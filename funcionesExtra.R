# install.packages("tidyverse")
# install.packages("paletteer")
# install.packages("ggthemes")
# install.packages("patchwork")
# install.packages("ggExtra")
# install.packages("corrplot")
# install.packages("GGally")
# install.packages("tidygeocoder") 
# install.packages("nortest") 
# install.packages("ggplotify") 
# install.packages("gridExtra")
# install.packages("scatterplot3d")



library(tidyverse)
library(paletteer)
library(ggthemes)
library(patchwork)
library(ggExtra)
library(corrplot)
library(GGally)
library(tidygeocoder)
library(nortest)
library(ggplotify)
library(gridExtra)
library(scatterplot3d)


#' Cambiar las dimensiones de gráficas de salida
#'
#' @param w Ancho (width) de salida
#' @param h Alto (height) de salida
#'
#' @examples
#' plot_dim(10,5)
#'
plot_dim <- \(w,h) options(repr.plot.width=w, repr.plot.height=h)




#' Retorna una lista de gráficas tipo histograma+boxplot con 
#' medias+-std sobre todas las columnas de ds
#'
#' @param ds Dataset cuyas columnas desea graficar
#' @param bins_=50 Número de cajas de los histogramas
#'
#' @examples
#' feat_plots(ds)
#' 
feat_plots <- function(ds, bins_=50) {
  lapply(
    colnames(ds)[1:length(ds)],
    \(col_name){

      # Calcular estadísticas
      x_mean <- mean(ds[[col_name]], na.rm = TRUE)
      x_sd   <- sd(ds[[col_name]], na.rm = TRUE)

      stats_df <- data.frame(
        x = c(x_mean, x_mean - x_sd, x_mean + x_sd),
        type = c("Media", "-1 SD", "+1 SD")
      )


      tema <- theme_minimal(base_size = 16) +
        theme(
          axis.title.x = element_text( size = 18),
          axis.text.x  = element_text(size = 16),
          axis.text.y  = element_text(size = 16),
          legend.text = element_text(size = 18)
        )
      p1 <- ds %>%
        ggplot(aes(x = .data[[col_name]])) +
        geom_histogram(fill = "cadetblue2", color = "black", bins = bins_) +
        
        geom_vline(
          data = stats_df,
          aes(xintercept = x, color = type, linetype = type),
          linewidth = 1
        ) +
        
        scale_color_manual(
          name = "Estadísticos",
          values = c(
            "Media" = "#1F4E5F",
            "-1 SD" = "#5FA4B8",
            "+1 SD" = "#5FA4B8"
          )
        ) +
        scale_linetype_manual(
          name = "Estadísticos",
          values = c(
            "Media" = "solid",
            "-1 SD" = "dashed",
            "+1 SD" = "dashed"
          )
        ) +
        labs( title = col_name, y="Cuentas") +
        tema

      p2 <- ds %>%
        ggplot(aes(x = .data[[col_name]])) +
        geom_boxplot(fill = "cadetblue2", color = "black") +
        scale_y_continuous(breaks = c()) +
        # scale_x_continuous(breaks = c()) +
        # labs(x = "")
        tema

      (p1 / p2) + plot_layout(heights = c(3, 1))
    }
  )
}



#' Ajustar distribución de Zipf a una determinada columna
#'
#' @param df Dataset con la columna a ajustar
#' @param var_name Nombre de la columna a ajustar
#'
#' @examples
#' pred_zipf(ds, "col1")
#' 
pred_zipf <- function(df, var_name){

    # Filtro para eliminar los datos nulos (cuyo logaritmo no existe)
    df2 <- df %>%
    filter(
        !is.na(counts),
        !is.na(ranking),
        counts > 0,
        ranking > 0
    )

    # Ajusto la ley de zipf
    fit <- lm(log(counts) ~ log(ranking), data = df2)

    a <- coef(fit)[1]        # intercept → log(C)
    s <- -coef(fit)[2]       # slope with sign change

    # Añado al df la columna con el ajuste
    df2 <- df2 %>%
    mutate(zipf_pred = exp(a) * ranking^(-s))


    # grafico los resultados
    ggplot(df2, aes(x = ranking, y = counts)) +
    geom_col() + 
    geom_line(
        aes(y = zipf_pred),
        color = "red",
        linewidth = 1.3
    ) + 
    labs(
        title = var_name,
        subtitle = paste0("Ajuste: counts ≈ ", round(a, 3)," · ranking^-", round(s, 3), "\nBins=", nrow(df)),
        x = "Ranking",
        y = "Cuentas"
    ) +
    scale_y_continuous(limits=c(0,1.1*max(df$counts)))+
    theme_minimal(base_size = 14)

}


#' Calcular distancia mínima de cada punto a la costa
#'
#' @param ds: data.frame con columnas Longitude, Latitude (tus muestras)
#' @param coast: data.frame con columnas Longitude, Latitude (los ~100 puntos de costa)
#'
#' @return vector numérico con la distancia mínima a la costa (en metros)
#' 
#' @examples
#' nearest_coast_distance(ds, coast_df)
#'
nearest_coast_distance <- function(ds, coast, R = 6371000) {
  # R: radio de la Tierra en metros (aprox)

  stopifnot(all(c("Longitude", "Latitude") %in% names(ds)))
  stopifnot(all(c("Longitude", "Latitude") %in% names(coast)))

  to_rad <- function(x) x * pi / 180

  # Pasamos todo a radianes
  lon_ds  <- to_rad(ds$Longitude)
  lat_ds  <- to_rad(ds$Latitude)
  lon_c   <- to_rad(coast$Longitude)
  lat_c   <- to_rad(coast$Latitude)

  n <- length(lon_ds)
  dist_min <- numeric(n)

  for (i in seq_len(n)) {
    dlat <- lat_c - lat_ds[i]
    dlon <- lon_c - lon_ds[i]

    # Calculo la distancia considerando coordendas esféricas
    a <- sin(dlat / 2)^2 +
         cos(lat_ds[i]) * cos(lat_c) * sin(dlon / 2)^2

    c <- 2 * atan2(sqrt(a), sqrt(1 - a))
    d <- R * c  # distancias a todos los puntos de costa

    dist_min[i] <- min(d)  # distancia mínima a la costa
  }

  dist_min
}


#' Estudiar normalidad de los datos de un dataframe mediante
#' qqplots, test y comparación distrib-histograma.
#' 
#' @param ds data.frame con columnas a analizar
#' @param bins_ número de bins de los histogramas
#'
#' @return lista de gráficos, uno por columna
#' 
#' @examples
#' feat_plots_normality(ds)
#'
feat_plots_normality <- function(ds, bins_ = 50) {
  lapply(
    colnames(ds)[1:length(ds)],
    \(col_name) {
      
      # Vector de datos (sin NAs)
      x <- ds[[col_name]]
      x_no_na <- x[!is.na(x)]
      
      # Calcular estadísticas
      x_mean <- mean(x_no_na)
      x_sd   <- sd(x_no_na)
      
      stats_df <- data.frame(
        x    = c(x_mean, x_mean - x_sd, x_mean + x_sd),
        type = c("Media", "-1 SD", "+1 SD")
      )
      
      # Test de Lilliefors (normalidad)
      lillie_res <- lillie.test(x_no_na)
      pval       <- lillie_res$p.value
      p_label    <- paste0(
        "Lilliefors p-value = ",
        formatC(pval, format = "e", digits = 2)
      )
      
      # Histograma + normal teórica + líneas de media y ±1SD
      p1 <- data.frame(x = x_no_na) %>%
        ggplot(aes(x = x)) +
        geom_histogram(
          aes(y = ..density..),
          fill  = "cadetblue2",
          color = "black",
          bins  = bins_
        ) +
        # Curva normal teórica ajustada (misma media y sd)
        stat_function(
          fun  = dnorm,
          args = list(mean = x_mean, sd = x_sd),
          color = "red",
          linewidth = 1.2
        ) +
        # Líneas verticales de media y ±1 SD
        geom_vline(
          data  = stats_df,
          aes(xintercept = x, color = type, linetype = type),
          linewidth = 1
        ) +
        scale_color_manual(
          name = "Estadísticos",
          values = c(
            "Media" = "#1F4E5F",
            "-1 SD" = "#5FA4B8",
            "+1 SD" = "#5FA4B8"
          )
        ) +
        scale_linetype_manual(
          name = "Estadísticos",
          values = c(
            "Media" = "solid",
            "-1 SD" = "dashed",
            "+1 SD" = "dashed"
          )
        ) +
        labs(
          x        = "",
          y        = "Densidad",
          title    = col_name,
          subtitle = p_label
        ) +
        theme_minimal(base_size = 16) +
        theme(
          axis.title.x = element_text(face = "bold", size = 18),
          axis.text.x  = element_text(size = 16)
        )
      
      # Q–Q plot
      p2 <- ggplot(data.frame(x = x_no_na), aes(sample = x)) +
        stat_qq(color = "cadetblue4") +
        stat_qq_line(color = "red") +
        labs(
          x = "Cuantiles teóricos",
          y = "Cuantiles muestrales"
        ) +
        theme_minimal(base_size = 14)
      
      # Combinación: histograma arriba, QQ abajo
      (p1 / p2) 
    }
  )
}

#' Plot de correlación customizado
custom_corr <- \(ds, title=""){
    corrplot(
    cor(ds),
    method = "color",
    type = "upper",
    diag =FALSE,
    outline = TRUE,       # dibuja el borde de los cuadros
    addgrid.col = "black", # bordes negros,
    tl.col = "black", 
    tl.cex=ifelse(ncol(ds)<=3, 1.5, 1.4),
    tl.srt = ifelse(ncol(ds)<=3, 0, 20),
    tl.offset = 0.5,
    addCoef.col = "black",       # añade texto
    number.cex = ifelse(ncol(ds)<3, 4, 2),            # tamaño del texto
    mar = c(0,0,4,0),            # márgenes
    title=title,
    cex.main = 1.8
)
}


#' Modifificación feat_plots con densidades en vez de histogramas
#' 
feat_plots2 <- function(ds, bins_=50) {
  lapply(
    colnames(ds),
    \(col_name){
      if (col_name!="Drinks"){
        p1 <- ds %>%
              arrange(Drinks) %>%
              ggplot(aes(x = .data[[col_name]], group = factor(Drinks), fill = factor(Drinks), alpha = factor(Drinks))) +
              geom_density(color = "black") +
              scale_alpha_manual(values = c("0" = 1, "1" = 0.5)) +
              labs(x = "", title = col_name) +
              tema1

        p2 <- ds %>%
          ggplot(aes(x = .data[[col_name]], group= Drinks, fill = Drinks)) +
          geom_boxplot(color = "black") +
          scale_y_continuous(breaks = c()) +
          scale_x_continuous(breaks = c()) +
          labs(x = "")

        (p1 / p2) + plot_layout(heights = c(3, 1))
        }
    }
  )
}


pca_3d <- function(data, op1=0.5, op2=1, labels = NULL, clusters = NULL, scale_data = TRUE,
                   width = 1000, height = 800) {
  
  # 1. Solo columnas numéricas
  data_num <- data[, sapply(data, is.numeric), drop = FALSE]
  
  # 2. PCA
  pca <- prcomp(data_num, scale. = scale_data)
  
  # 3 PCs
  pcs <- as.data.frame(pca$x[, 1:3])
  colnames(pcs) <- c("PC1", "PC2", "PC3")
  
  # Añadir labels
  if (!is.null(labels)) {
    if (length(labels) != nrow(pcs))
      stop("labels debe tener la misma longitud que las filas del dataset.")
    pcs$label <- labels
  } else {
    pcs$label <- ""
  }
  
  # Varianza explicada
  var_exp <- round(100 * summary(pca)$importance[2, 1:3], 2)
  
  # Clusters
  if (!is.null(clusters)) {
    if (length(clusters) != nrow(pcs))
      stop("clusters debe tener misma longitud que las filas del dataset.")
    pcs$cluster <- factor(clusters)
  }
  
  # Loadings (direcciones)
  loadings <- as.data.frame(pca$rotation[, 1:3])
  loadings$varname <- rownames(loadings)
  
  scale_factor <- max(abs(as.matrix(pcs[,1:3]))) * 0.8
  loadings[,1:3] <- loadings[,1:3] * scale_factor
  
  
  # --- FIGURA DE PUNTOS ---
  if (!is.null(clusters)) {
    
    pcs$cluster_bin <- as.logical(pcs$cluster %in% c("TRUE", "1", "T"))
    
    # Trace 1: cluster TRUE (con texto permanente)
    fig <- plot_ly(
      data = pcs[pcs$cluster_bin == TRUE, ],
      x = ~PC1, y = ~PC2, z = ~PC3,
      type = "scatter3d",
      mode = "markers+text",    # ← muestra el label permanentemente
      text = ~label,            # ← nombre visible
      textposition = "top center",
      hoverinfo = "text",
      color = I("red"),
      marker = list(size = 4, opacity = op2),
      name = "Cluster TRUE",
      width = width,
      height = height
    )
    
    # Trace 2: cluster FALSE (sin texto, opacidad baja)
    fig <- fig %>% add_trace(
      data = pcs[pcs$cluster_bin == FALSE, ],
      x = ~PC1, y = ~PC2, z = ~PC3,
      type = "scatter3d",
      mode = "markers",
      text = "",                 # ← NO muestra texto
      hoverinfo = "none",
      color = I("blue"),
      marker = list(size = 4, opacity = op1),
      name = "Cluster FALSE"
    )
    
  } else {
    
    # Caso sin clusters: solo texto en hover
    fig <- plot_ly(
      data = pcs,
      x = ~PC1, y = ~PC2, z = ~PC3,
      type = "scatter3d",
      mode = "markers+text",
      text = ~label,
      textposition = "top center",
      hoverinfo = "text",
      marker = list(size = 3, opacity = 0.5),
      width = width,
      height = height
    )
  }
  
  
  # --- AÑADIR FLECHAS (loadings) ---
  for (i in 1:nrow(loadings)) {
    fig <- fig %>% add_trace(
      x = c(0, loadings$PC1[i]),
      y = c(0, loadings$PC2[i]),
      z = c(0, loadings$PC3[i]),
      type = "scatter3d",
      mode = "lines+text",
      text = loadings$varname[i],
      textposition = "top center",
      line = list(width = 6),
      showlegend = FALSE,
      inherit = FALSE
    )
  }
  
  
  # --- LAYOUT ---
  fig <- fig %>% layout(
    title = "PCA en 3 dimensiones",
    scene = list(
      xaxis = list(title = paste0("PC1 (", var_exp[1], "%)")),
      yaxis = list(title = paste0("PC2 (", var_exp[2], "%)")),
      zaxis = list(title = paste0("PC3 (", var_exp[3], "%)"))
    )
  )
  
  return(fig)
}






#' Retorna una lista de gráficas tipo histograma+boxplot con 
#' medias+-std sobre todas las columnas de ds
#'
#' @param ds Dataset cuyas columnas desea graficar
#' @param bins_=50 Número de cajas de los histogramas
#'
#' @examples
#' feat_plots(ds)
#' 
feat_hists <- function(ds, bins_=50) {
  lapply(
    colnames(ds)[1:length(ds)],
    \(col_name){

      # Calcular estadísticas
      x_mean <- mean(ds[[col_name]], na.rm = TRUE)
      x_sd   <- sd(ds[[col_name]], na.rm = TRUE)

      stats_df <- data.frame(
        x = c(x_mean, x_mean - x_sd, x_mean + x_sd),
        type = c("Media", "-1 SD", "+1 SD")
      )


      tema <- theme_minimal(base_size = 16) +
        theme(
          axis.title.x = element_text( size = 18),
          axis.text.x  = element_text(size = 16),
          axis.text.y  = element_text(size = 16),
          legend.text = element_text(size = 18)
        )
      p1 <- ds %>%
        ggplot(aes(x = .data[[col_name]])) +
        geom_histogram(fill = "cadetblue2", color = "black", bins = bins_) +
        
        geom_vline(
          data = stats_df,
          aes(xintercept = x, color = type, linetype = type),
          linewidth = 1
        ) +
        
        scale_color_manual(
          name = "Estadísticos",
          values = c(
            "Media" = "#1F4E5F",
            "-1 SD" = "#5FA4B8",
            "+1 SD" = "#5FA4B8"
          )
        ) +
        scale_linetype_manual(
          name = "Estadísticos",
          values = c(
            "Media" = "solid",
            "-1 SD" = "dashed",
            "+1 SD" = "dashed"
          )
        ) +
        labs( title = col_name, y="Cuentas") +
        tema

      p1
    }
  )
}

#' Retorna una lista de gráficas tipo histograma+boxplot con 
#' medias+-std sobre todas las columnas de ds
#'
#' @param ds Dataset cuyas columnas desea graficar
#' @param bins_=50 Número de cajas de los histogramas
#'
#' @examples
#' feat_plots(ds)
#' 
feat_boxs <- function(ds, bins_=50) {
  lapply(
    colnames(ds)[1:length(ds)],
    \(col_name){
      tema <- theme_minimal(base_size = 16) +
        theme(
          axis.title.x = element_text( size = 18),
          axis.text.x  = element_text(size = 16),
          axis.text.y  = element_text(size = 16),
          legend.text = element_text(size = 18)
        )

      p2 <- ds %>%
        ggplot(aes(y = .data[[col_name]])) +
        geom_boxplot(fill = "cadetblue2", color = "black") +
        # scale_y_continuous(breaks = c()) +
        scale_x_continuous(breaks = c()) +
        # labs(x = "")
        labs( title = col_name, y="Cuentas") +
        tema

      p2
    }
  )
}


#' Plot + tabla de cuantiles para una variable
#'
#' @param ds data.frame con los datos
#' @param col_name nombre de la columna (string), por ejemplo "RmsxHousehold"
#' @param probs vector de probabilidades de cuantiles (opcional)
#'
#' @return objeto patchwork con gráfico a la izquierda y tabla a la derecha
plot_feat_with_quantiles <- function(ds, col_name,
                                     probs = c(0, 0.25, 0.50, 0.75, 0.99, 1.0)) {
  # Comprobaciones básicas
  if (!col_name %in% names(ds)) {
    stop("La columna '", col_name, "' no existe en el data.frame.")
  }

  # Ajustar dimensiones si quieres (opcional: quita si lo haces fuera)
  if (exists("plot_dim")) {
    plot_dim(16, 6)
  }

  # 1. Plot con tu función feat_plots (asumo que ya la tienes definida)
  p_list <- feat_plots(ds[col_name])
  p      <- p_list[[1]]

  # 2. Cálculo de cuantiles
  vec <- ds[[col_name]]
  quants <- quantile(vec, probs, na.rm = TRUE)

  quant_table <- data.frame(
    quantile = names(quants),
    value    = as.numeric(quants)
  )

  # 3. Tema de la tabla más grande
  tabla_theme <- ttheme_minimal(
    base_size = 18,   # aumenta o reduce letra
    core = list(
      padding = unit(c(6, 6), "mm")  # padding en celdas
    ),
    colhead = list(
      padding = unit(c(6, 6), "mm")
    )
  )

  tbl_grob <- tableGrob(
    quant_table,
    rows  = NULL,
    theme = tabla_theme
  )

  tbl_pw <- wrap_elements(tbl_grob)

  # 4. Combinar gráfico + tabla
  plt_final <- wrap_plots(p, tbl_pw, widths = c(2, 1))

  return(plt_final)
}


pca_3d_static <- function(data, 
                          op1 = 0.3,  # opacidad "baja" (cluster FALSE)
                          op2 = 1,    # opacidad "alta" (cluster TRUE)
                          labels = NULL, 
                          clusters = NULL, 
                          scale_data = TRUE,
                          point_size = 1.5,   # un poco más grande,
                          title ="",
                          ...) {
  # Necesita: library(scatterplot3d)
  
  # 1. Solo columnas numéricas
  data_num <- data[, sapply(data, is.numeric), drop = FALSE]
  
  # 2. PCA
  pca <- prcomp(data_num, scale. = scale_data)
  
  # Primeras 3 PCs
  pcs <- as.data.frame(pca$x[, 1:3])
  colnames(pcs) <- c("PC1", "PC2", "PC3")
  
  # Añadir labels
  if (!is.null(labels)) {
    if (length(labels) != nrow(pcs))
      stop("labels debe tener la misma longitud que las filas del dataset.")
    pcs$label <- as.character(labels)
  } else {
    pcs$label <- ""
  }
  
  # Varianza explicada
  var_exp <- round(100 * summary(pca)$importance[2, 1:3], 2)
  
  # Clusters
  if (!is.null(clusters)) {
    if (length(clusters) != nrow(pcs))
      stop("clusters debe tener misma longitud que las filas del dataset.")
    pcs$cluster <- factor(clusters)
    pcs$cluster_bin <- pcs$cluster %in% c("TRUE", "1", "T", TRUE)
  } else {
    pcs$cluster_bin <- NA
  }
  
  # Loadings (direcciones)
  loadings <- as.data.frame(pca$rotation[, 1:3])
  loadings$varname <- rownames(loadings)
  
  # Escalar flechas
  scale_factor <- max(abs(as.matrix(pcs[, 1:3]))) * 0.8
  loadings[, 1:3] <- loadings[, 1:3] * scale_factor
  
  # ===========================
  #  COLOR Y OPACIDAD DE PUNTOS
  # ===========================
  n <- nrow(pcs)
  col_vec <- rep("grey70", n)
  
  if (!is.null(clusters)) {
    # cluster TRUE: rojo opaco
    col_true  <- grDevices::adjustcolor("red",  alpha.f = op2)
    # cluster FALSE: azul transparente
    col_false <- grDevices::adjustcolor("blue", alpha.f = op1)
    
    col_vec[pcs$cluster_bin]  <- col_true
    col_vec[!pcs$cluster_bin] <- col_false
  }
  
  # ===========================
  #  GRÁFICA 3D ESTÁTICA
  # ===========================
  s3d <- scatterplot3d(
    x = pcs$PC1,
    y = pcs$PC2,
    z = pcs$PC3,
    color       = col_vec,
    pch         = 16,
    cex.symbols = point_size,   # tamaño de los puntos
    xlab  = paste0("PC1 (", var_exp[1], "%)"),
    ylab  = paste0("PC2 (", var_exp[2], "%)"),
    zlab  = paste0("PC3 (", var_exp[3], "%)"),
    main  = ifelse(title!="",title,"PCA en 3 dimensiones"),
    cex.lab  = 1.5,   # tamaño etiquetas de ejes
    cex.axis = 1.3,   # tamaño ticks ejes
    cex.main = 1.6,   # tamaño título
    ...
  )
  
  # ===========================
  #  LABELS SOLO PARA CLUSTER TRUE
  # ===========================
  if (!is.null(clusters) && !is.null(labels)) {
    idx_true <- which(pcs$cluster_bin)
    if (length(idx_true) > 0) {
      coords_true <- s3d$xyz.convert(
        pcs$PC1[idx_true],
        pcs$PC2[idx_true],
        pcs$PC3[idx_true]
      )
      text(
        x = coords_true$x,
        y = coords_true$y,
        labels = pcs$label[idx_true],
        pos = 3,
        cex = 1.0   # tamaño de texto de los puntos TRUE
      )
    }
  }
  
  # ===========================
  #  FLECHAS DE LOADINGS
  # ===========================
  origin_2d <- s3d$xyz.convert(0, 0, 0)
  
  for (i in seq_len(nrow(loadings))) {
    end_2d <- s3d$xyz.convert(
      loadings$PC1[i],
      loadings$PC2[i],
      loadings$PC3[i]
    )
    
    # Flecha desde el origen al extremo del loading
    arrows(
      x0 = origin_2d$x, y0 = origin_2d$y,
      x1 = end_2d$x,    y1 = end_2d$y,
      length = 0.10,
      lwd    = 2
    )
    
    # Nombre de la variable en la punta de la flecha
    text(
      x = end_2d$x,
      y = end_2d$y,
      labels = loadings$varname[i],
      pos = 3,
      cex = 1.1   # tamaño texto nombres de variables
    )
  }
  
  invisible(list(pca = pca, scatter = s3d, pcs = pcs, loadings = loadings))
}

