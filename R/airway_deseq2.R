# RNA-seq differential expression with DESeq2 on the public airway dataset.
#
# Data: Himes et al. 2014, PLoS One 9:e99625, doi:10.1371/journal.pone.0099625
# (GEO GSE52778). Four primary human airway smooth-muscle cell lines, each
# untreated or treated with 1 µM dexamethasone for 18 h. Counts come from the
# Bioconductor 'airway' package.
#
# Design: ~ cell + dex  (paired by cell line, so donor differences are removed
# before testing the dexamethasone effect).
#
# Outputs (results/rnaseq/):
#   deseq2_dex_vs_untrt.csv     full results table (not committed; ~2 MB)
#   deseq2_top100.csv           100 genes with the smallest adjusted p-values
#   top_genes.bed               top 50 genes, for IGV or the UCSC Genome Browser
#   igv_batch.txt               IGV batch script that loads hg19 and the BED
# Figures (docs/figures/): rnaseq_pca.png, rnaseq_ma.png, rnaseq_volcano.png
#
# Run from the repository root:  Rscript R/airway_deseq2.R

suppressPackageStartupMessages({
  library(DESeq2)
  library(airway)
})

out_dir <- file.path("results", "rnaseq")
fig_dir <- file.path("docs", "figures")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)

data("airway")
se <- airway
se$dex <- relevel(se$dex, ref = "untrt")

dds <- DESeqDataSet(se, design = ~ cell + dex)
# Pre-filter: keep genes with >= 10 reads in at least 4 samples (smallest group size)
keep <- rowSums(counts(dds) >= 10) >= 4
dds <- dds[keep, ]
cat(sprintf("Genes kept after filtering: %d of %d\n", sum(keep), length(keep)))

dds <- DESeq(dds, quiet = TRUE)
res <- results(dds, contrast = c("dex", "trt", "untrt"), alpha = 0.05)
res_shr <- lfcShrink(dds, coef = "dex_trt_vs_untrt", type = "normal", quiet = TRUE)
summary(res)

# --- results table -----------------------------------------------------------
tab <- data.frame(
  gene_id        = rownames(res),
  baseMean       = res$baseMean,
  log2FC         = res$log2FoldChange,
  log2FC_shrunk  = res_shr$log2FoldChange,
  lfcSE          = res$lfcSE,
  pvalue         = res$pvalue,
  padj           = res$padj
)
tab <- tab[order(tab$padj), ]
write.csv(tab, file.path(out_dir, "deseq2_dex_vs_untrt.csv"), row.names = FALSE)
write.csv(head(tab, 100), file.path(out_dir, "deseq2_top100.csv"), row.names = FALSE)

sig <- subset(tab, !is.na(padj) & padj < 0.05)
cat(sprintf("padj < 0.05: %d genes (%d up, %d down)\n",
            nrow(sig), sum(sig$log2FC > 0), sum(sig$log2FC < 0)))
sig_lfc1 <- subset(sig, abs(log2FC) > 1)
cat(sprintf("padj < 0.05 and |log2FC| > 1: %d genes\n", nrow(sig_lfc1)))

# Known glucocorticoid-response genes as a sanity check
known <- c(FKBP5 = "ENSG00000096060", TSC22D3 = "ENSG00000157514",
           PER1 = "ENSG00000179094", KLF15 = "ENSG00000163884",
           DUSP1 = "ENSG00000120129")
chk <- tab[match(known, tab$gene_id), c("gene_id", "log2FC", "padj")]
chk$symbol <- names(known)
print(chk[, c("symbol", "gene_id", "log2FC", "padj")], row.names = FALSE)

# --- figures ----------------------------------------------------------------
vsd <- vst(dds, blind = FALSE)
pca <- prcomp(t(assay(vsd)[order(-apply(assay(vsd), 1, var))[1:500], ]))
pv <- round(100 * pca$sdev^2 / sum(pca$sdev^2))
png(file.path(fig_dir, "rnaseq_pca.png"), width = 1200, height = 900, res = 180)
cols <- c(untrt = "#4477AA", trt = "#EE6677")
pchs <- c(15, 16, 17, 18)[as.integer(factor(vsd$cell))]
plot(pca$x[, 1], pca$x[, 2], col = cols[as.character(vsd$dex)], pch = pchs, cex = 1.6,
     xlab = sprintf("PC1 (%d%%)", pv[1]), ylab = sprintf("PC2 (%d%%)", pv[2]),
     main = "PCA of top 500 variable genes (VST)")
legend("topright", c("untreated", "dexamethasone", levels(factor(vsd$cell))),
       col = c(cols, rep("grey30", 4)), pch = c(16, 16, 15:18), bty = "n", cex = 0.8)
dev.off()

png(file.path(fig_dir, "rnaseq_ma.png"), width = 1200, height = 900, res = 180)
plotMA(res_shr, ylim = c(-5, 5), main = "MA plot, dexamethasone vs untreated (shrunken LFC)")
dev.off()

png(file.path(fig_dir, "rnaseq_volcano.png"), width = 1200, height = 1000, res = 180)
v <- subset(tab, !is.na(padj))
is_sig <- v$padj < 0.05 & abs(v$log2FC) > 1
plot(v$log2FC, -log10(v$pvalue), pch = 20, cex = 0.4,
     col = ifelse(is_sig, "#EE6677", "grey70"),
     xlab = "log2 fold change (dex / untreated)", ylab = "-log10 p-value",
     main = "Volcano plot (red: padj < 0.05 and |log2FC| > 1)")
lab <- v[match(known, v$gene_id), ]
text(lab$log2FC, -log10(lab$pvalue), names(known), pos = 4, cex = 0.7)
dev.off()

# --- genome browser export ----------------------------------------------------
# airway's row ranges are exons per gene (GRCh37 / Ensembl 75); collapse to gene span.
gr <- unlist(range(rowRanges(dds)))
top <- head(sig_lfc1[order(sig_lfc1$padj), ], 50)
g <- gr[top$gene_id]
chrom <- as.character(GenomicRanges::seqnames(g))
chrom <- ifelse(grepl("^chr", chrom), chrom, paste0("chr", chrom))
chrom[chrom == "chrMT"] <- "chrM"
bed <- data.frame(
  chrom = chrom,
  start = GenomicRanges::start(g) - 1,        # BED is 0-based, half-open
  end   = GenomicRanges::end(g),
  name  = top$gene_id,
  score = pmin(1000, round(-log10(top$padj) * 10)),
  strand = as.character(GenomicRanges::strand(g))
)
bed_path <- file.path(out_dir, "top_genes.bed")
writeLines('track name="dex_DE_top50" description="airway DESeq2 top 50 (padj<0.05, |LFC|>1)" useScore=1',
           bed_path)
write.table(bed, bed_path, sep = "\t", quote = FALSE, row.names = FALSE, col.names = FALSE,
            append = TRUE)

writeLines(c("new", "genome hg19", "load results/rnaseq/top_genes.bed",
             sprintf("goto %s:%d-%d", bed$chrom[1], bed$start[1] - 5000, bed$end[1] + 5000),
             "snapshotDirectory docs/figures", "snapshot igv_top_gene.png"),
           file.path(out_dir, "igv_batch.txt"))

writeLines(capture.output(sessionInfo()), file.path(out_dir, "sessionInfo.txt"))
cat("Done.\n")
