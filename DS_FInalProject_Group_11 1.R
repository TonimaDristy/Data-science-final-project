install.packages("dplyr")
install.packages("tm")
install.packages("SnowballC")
install.packages("textclean")
install.packages("cluster")
install.packages("factoextra")
install.packages("dbscan")
install.packages("tokenizers")
install.packages(c("hunspell", "textstem"))
install.packages("tidyverse")
install.packages("tidytext")
install.packages("sylly.en")
install.packages("koRpus.lang.en")




library(tm) 
library(SnowballC)  
library(textclean)  
library(hunspell)  
library(textstem)
library(dplyr)
library(cluster)
library(factoextra)
library(dbscan)
library(syuzhet)
library(NLP)
library(tokenizers)
library(RColorBrewer)
library(stringi)
library(reshape2)
library(tidyverse)
library(tidytext)

mydata<-read.csv("C:/R/data_amazon.- Sheet1.csv",header=TRUE,sep=",")
str(mydata)
colSums(is.na(mydata) | mydata == "" )


clean_data <- mydata[!(is.na(mydata$Title) | mydata$Title == "" |
                         is.na(mydata$Review) | mydata$Review == ""), ]




set.seed(123)
sample <- clean_data[sample(nrow(clean_data),5000), ]
reviews_raw <-as.character(sample$Review)


corpus <- iconv(sample$Review)
corpus <- VCorpus(VectorSource(corpus))

inspect((corpus[1:5]))


corpus <- tm_map(corpus, content_transformer(tolower))
corpus <- tm_map(corpus, removeNumbers)
corpus <- tm_map(corpus, removePunctuation)
corpus <- tm_map(corpus, stripWhitespace)
corpus <- tm_map(corpus, removeWords, stopwords("english"))


removeEmoji <- content_transformer(function(x) {
  stri_replace_all_regex(x, "[\\p{Emoji_Presentation}\\p{Emoji}]", "")
})

corpus <- tm_map(corpus, removeEmoji)

clean_text <- sapply(corpus, content)





tokens_list <- tokenize_words(clean_text, lowercase = TRUE)

stemmed_text <- sapply(tokens_list, wordStem, language = "en")
lemmatized_text <- sapply(tokens_list, lemmatize_words)

stemmed_text <- sapply(stemmed_text, paste, collapse = " ")
lemmatized_text <- sapply(lemmatized_text, paste, collapse = " ")




reviews_df <- data.frame(
  doc_id = seq_along(clean_text),
  raw = reviews_raw,
  cleaned = clean_text,
  stemmed = stemmed_text,
  lemmatized = lemmatized_text,
  stringsAsFactors = FALSE
)




review_final <- lemmatized_text



dtm <- DocumentTermMatrix(review_final)
dtm <- DocumentTermMatrix(review_final,
                          control = list(wordLengths = c(2, Inf)))



tfidf <- weightTfIdf(dtm)
tfidfTrim <- removeSparseTerms(tfidf, 0.99)

tfidfMat <- as.matrix(tfidfTrim)
tfidfMat <- tfidfMat[, apply(tfidfMat, 2, sd, na.rm = TRUE) > 0, drop = FALSE]
tfidfScaled <- scale(tfidfMat)




pca <- prcomp(tfidfScaled, center = TRUE, scale. = TRUE)

pca_df <- data.frame(
  doc_id = seq_along(clean_text),
  PC1 = pca$x[, 1],
  PC2 = pca$x[, 2]
)



syuzhet_scores <- get_sentiment(reviews_df$lemmatized, method = "syuzhet")

reviews_df$sentiment_score <- syuzhet_scores
reviews_df$sentiment_label <- ifelse(reviews_df$sentiment_score > 0, "positive",
                                     ifelse(reviews_df$sentiment_score < 0, "negative", "neutral"))

table(reviews_df$sentiment_label)





set.seed(123)
k <- 3
kmeans_res <- kmeans(tfidfScaled, centers = k, nstart = 25)
pca_df$kmeans_cluster <- factor(kmeans_res$cluster)

p_kmeans <- ggplot(pca_df, aes(PC1, PC2, color = kmeans_cluster)) +
  geom_point(size=2, alpha=0.8) + ggtitle("K-means clusters (k=3)") + theme_minimal()
print(p_kmeans)




distance <- dist(tfidfScaled, method = "euclidean")
hc <- hclust(distance, method = "ward.D2")
hc_cluster <- cutree(hc, k = k)
pca_df$hc_cluster <- factor(hc_cluster)

plot(hc, hang = -1, labels=FALSE)

p_hclust <- ggplot(pca_df, aes(PC1, PC2, color = hc_cluster)) +
  geom_point(size=2, alpha=0.8) + ggtitle("Hierarchical clusters (k=3)") + theme_minimal()
print(p_hclust)





pc_for_db <- pca$x[,1:5]
k_nn <- 4
kNNd <- kNNdist(as.matrix(pc_for_db), k = k_nn)
eps_guess <- as.numeric(quantile(kNNd, 0.90))
dbscan_res <- dbscan(as.matrix(pc_for_db), eps = eps_guess, minPts = 5)
pca_df$dbscan_cluster <- factor(ifelse(dbscan_res$cluster == 0, NA, dbscan_res$cluster))


p_dbscan <- ggplot(pca_df, aes(PC1, PC2, color = dbscan_cluster)) +
  geom_point(size=2, alpha=0.8, na.rm=TRUE) + 
  ggtitle(paste0("DBSCAN clusters (eps=", round(eps_guess,3), ")")) + theme_minimal()

print(p_dbscan)



combined <- left_join(pca_df, reviews_df %>% 
                        select(doc_id, sentiment_label, sentiment_score), by = "doc_id")

cat("K-means vs Sentiment:")
print(table(combined$kmeans_cluster, combined$sentiment_label))

cat("Hierarchical vs Sentiment:")
print(table(combined$hc_cluster, combined$sentiment_label))

cat("DBSCAN vs Sentiment:")
print(table(combined$dbscan_cluster, combined$sentiment_label, useNA = "ifany"))

sil_km <- silhouette(kmeans_res$cluster, distance)
cat("K-means average silhouette:", mean(sil_km[, "sil_width"]))

sil_hc <- silhouette(hc_cluster, distance)
cat("Hierarchical average silhouette:", mean(sil_hc[, "sil_width"]))




reviews_df$kmeans_cluster <- kmeans_res$cluster
reviews_df$hclust_cluster <- hc_cluster
reviews_df$dbscan_cluster <- dbscan_res$cluster





sentiment_count <- table(reviews_df$sentiment_label)
sentiment_count


ggplot(reviews_df, aes(x = sentiment_label, fill = sentiment_label)) +
  geom_bar() +
  labs(title = "Distribution of Sentiment in Reviews", x = "Sentiment", y = "Count") +
  scale_fill_manual(values = c("positive"="green", "neutral"="blue", "negative"="red")) +
  theme_minimal()










