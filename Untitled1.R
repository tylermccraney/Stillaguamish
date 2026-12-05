library(tidyverse)
library(readxl)
library(ggtree)
library(patchwork)

name_repair <-
  function(names){
    names <- 
      tolower(names) |>
      gsub(pattern="[^A-Za-z0-9_%]+", replacement="_") |> 
      gsub(pattern="%", replacement="percent", fixed=TRUE)
    is_dup <- 
      names %in% names[duplicated(names)]
    if(any(is_dup)){
      suffixes <- 
        ave(names, names, FUN=function(x) paste0("_", seq_along(x)))
      names[is_dup] <- 
        paste0(names[is_dup], suffixes[is_dup])}
    return(names)}

excel_sheets("../data-from-Seth/StillaguamishChinook_GenotypeMaster_v1_11182026.xlsx")

gt <- 
  read_excel(
    path="../data-from-Seth/StillaguamishChinook_GenotypeMaster_v1_11182026.xlsx", 
    sheet="GENOTYPES", 
    .name_repair=name_repair,
    na=c(NA, "00")) |> 
  filter(!if_all(everything(), is.na)) |> 
  rename(id=sample_name)



cl <- 
  read_excel(
    path="../data-from-Seth/StillaguamishChinook_GenotypeMaster_v1_11182026.xlsx", 
    .name_repair=name_repair,
    sheet="COLLECTIONS") |> 
  filter(!if_all(everything(), is.na))

la <- 
  read_excel(
    path="../data-from-Seth/StillaguamishChinook_GenotypeMaster_v1_11182026.xlsx", 
    .name_repair=name_repair,
    sheet="LOCUS_ALLELES") |> 
  filter(!if_all(everything(), is.na))


qc <- 
  read_excel(
    path="../data-from-Seth/StillaguamishChinook_GenotypeMaster_v1_11182026.xlsx", 
    .name_repair=name_repair,
    sheet="QC") |> 
  filter(!if_all(everything(), is.na)) |> 
  rename(id=sample_name)



gt <- 
  mutate(gt, code=str_extract(string=id, pattern="^\\w{4}")) |> 
  relocate(code, .before=id)

table(gt$code, useNA="ifany")

table(gt$code, gt$ots_u07_07_161, useNA="ifany")

cl <-
  separate_wider_regex(
    data=cl, 
    cols=sample_desc_srs, 
    patterns=c(year="^\\d{4}", " ", desc=".+"), 
    cols_remove=FALSE)

table(cl$desc, cl$year, useNA="ifany")

table(cl$desc, cl$code, useNA="ifany")

cl$desc <- 
  gsub(
    pattern="captive brood/ 2021 juv intake inseason", 
    replacement="captive brood", 
    cl$desc)

excel_sheets("../Results_20260923_StillaguamishCaptiveBrood2026.xlsx")

bb26 <- 
  read_excel(
    path="../Results_20260923_StillaguamishCaptiveBrood2026.xlsx", 
    skip=1,
    .name_repair=name_repair,
    sheet="AllGenotypes") |>
  select(1:3) |>
  filter(!is.na(pit)) |> 
  rename(id=sample_name)

hb26 <- 
  read_excel(
    path="../Harvey Broodstock Results_2026_08_25_StillaguamishInSeasonAdults.xlsx", 
    .name_repair=name_repair,
    sheet="RESULTS") |> 
  rename(id=sample, pit=pitcode)

excel_sheets("../GenotypingReport_20250722_StillyProduction_BY24.xlsx")

bp24 <- 
  read_excel(
    path="../GenotypingReport_20250722_StillyProduction_BY24.xlsx", 
    .name_repair=name_repair,
    sheet="Brenner GENOTYPING_REPORT") |> 
  select(-brenner, -`_1`, -`_2`) |> 
  rename(id=sample)

hp24 <- 
  read_excel(
    path="../GenotypingReport_20250722_StillyProduction_BY24.xlsx", 
    .name_repair=name_repair,
    sheet="Harvey Genotyping Report") |> 
  select(-harvey, -`_1`, -`_2`, -`_3`) |> 
  rename(id=sample)

bio <- 
  bind_rows(
    `Results_20260923_StillaguamishCaptiveBrood2026.xlsx`=bb26, 
    `Harvey Broodstock Results_2026_08_25_StillaguamishInSeasonAdults.xlsx`=hb26, 
    `GenotypingReport_20250722_StillyProduction_BY24$Brenner GENOTYPING_REPORT.xlsx`=bp24, 
    `GenotypingReport_20250722_StillyProduction_BY24$Harvey Genotyping Report.xlsx`=hp24, 
    .id="spreadsheet") |>
  arrange(id)

names(gt)

table(gt$ots_sexy3_1, useNA="ifany")

gt <-
  gt |>
  rowwise() |>
  mutate(
    perc_grr=(sum(!is.na(c_across(6:38)))/33)*100, 
    perc_gb=(sum(!is.na(c_across(39:336)))/298)*100) |> 
  ungroup() |>
  relocate(perc_grr, perc_gb, .after=id)

gt33 <- 
  select(gt, 1:4, 6:7, 339, 8:40) |>
  relocate(ots37124_12267397, ots37124_12272852, .after=ots28_11062192) |> 
  relocate(ots37124_12277401, .after=ots28_11073102) |> 
  relocate(ots37124_12281207, .after=ots28_11077016)|>
  relocate(ots37124_12310649, .after=ots28_11095755)|>
  filter(perc_grr>=75, ifi_score<=2.5, is.na(excluded_from_analysis)) |>
  select(-excluded_from_analysis)


gt298 <- 
  select(gt, 1:4, 6:7, 339, 41:338) |>
  filter(perc_gb>=75, ifi_score<=2.5, is.na(excluded_from_analysis)) |>
  select(-excluded_from_analysis)

perc_id <- 
  (colSums(!is.na(gt298[7:304]))/nrow(gt298))*100

perc_id <- 
  enframe(perc_id)

gt292 <- 
  select(gt298, 1:6, pull(filter(perc_id, value>=75), name)) |>
  rowwise() |>
  mutate(
    perc_gb=(sum(!is.na(c_across(7:298)))/292)*100) |> 
  ungroup()


# all GRR markers above 75% threshold
(colSums(!is.na(gt33[7:39]))/nrow(gt33))*100




grr <- 
  filter(gt33, code %in% c("87AK", "94DO", "95DP", "96BT", "96EB")) |>
  separate_wider_position(cols=7:39, widths=c(a1=1, a2=1), names_sep="_") |>
  select(-code, -perc_grr, -perc_gb, -ifi_score, -ots_sexy3_1) |>
  column_to_rownames(var="id") |>
  as.matrix()



ht <- 
  haplo.stats::haplo.em(geno=grr, locus.label=names(gt33)[7:39])

E0L1 <- 
  mutate(
    ht$haplotype, 
    ots28_11023212=recode_values(ots28_11023212, "A" ~ 0, "G" ~ 1),
    ots28_11025336=recode_values(ots28_11025336, "A" ~ 0, "C" ~ 1),
    ots28_11033282=recode_values(ots28_11033282, "G" ~ 0, "A" ~ 1),
    ots28_11062192=recode_values(ots28_11062192, "C" ~ 0, "G" ~ 1),
    ots37124_12267397=recode_values(ots37124_12267397, "T" ~ 0, "C" ~ 1),
    ots37124_12272852=recode_values(ots37124_12272852, "T" ~ 0, "C" ~ 1),
    ots28_11070757=recode_values(ots28_11070757, "A" ~ 0, "G" ~ 1),
    ots28_11071377=recode_values(ots28_11071377, "T" ~ 0, "C" ~ 1),
    ots28_11072994=recode_values(ots28_11072994, "C" ~ 0, "T" ~ 1),
    ots28_11073102=recode_values(ots28_11073102, "T" ~ 0, "A" ~ 1),
    ots37124_12277401=recode_values(ots37124_12277401, "T" ~ 0, "A" ~ 1),
    ots28_11073668=recode_values(ots28_11073668, "T" ~ 0, "A" ~ 1),
    ots28_11075348=recode_values(ots28_11075348, "G" ~ 0, "A" ~ 1),
    ots28_11075712=recode_values(ots28_11075712, "C" ~ 0, "T" ~ 1),
    ots28_11077016=recode_values(ots28_11077016, "C" ~ 0, "T" ~ 1),
    ots28_11077172=recode_values(ots28_11077172, "G" ~ 0, "A" ~ 1),
    ots37124_12281207=recode_values(ots37124_12281207, "T" ~ 0, "A" ~ 1),
    ots28_11077576=recode_values(ots28_11077576, "A" ~ 0, "G" ~ 1),
    ots28_11095755=recode_values(ots28_11095755, "T" ~ 0, "A" ~ 1),
    ots37124_12310649=recode_values(ots37124_12310649, "A" ~ 0, "T" ~ 1),
    ots28_11143508=recode_values(ots28_11143508, "A" ~ 0, "G" ~ 1),
    ots28_11160599=recode_values(ots28_11160599, "T" ~ 0, "G" ~ 1),
    ots28_11164637=recode_values(ots28_11164637, "A" ~ 0, "C" ~ 1),
    ots28_11186543=recode_values(ots28_11186543, "T" ~ 0, "A" ~ 1),
    ots28_11201129=recode_values(ots28_11201129, "G" ~ 0, "T" ~ 1),
    ots28_11202190=recode_values(ots28_11202190, "C" ~ 0, "T" ~ 1),
    ots28_11202400=recode_values(ots28_11202400, "T" ~ 0, "C" ~ 1),
    ots28_11202863=recode_values(ots28_11202863, "A" ~ 0, "C" ~ 1),
    ots28_11205423=recode_values(ots28_11205423, "G" ~ 0, "A" ~ 1),
    ots28_11205993=recode_values(ots28_11205993, "C" ~ 0, "T" ~ 1), 
    ots28_11206740=recode_values(ots28_11206740, "C" ~ 0, "T" ~ 1),
    ots28_11207428=recode_values(ots28_11207428, "G" ~ 0, "T" ~ 1),
    ots28_11210919=recode_values(ots28_11210919, "C" ~ 0, "T" ~ 1))


E0L1 <- 
  as.matrix(E0L1)

E0L1s <- 
  scale(E0L1)

E0L1sd <- 
  dist(E0L1s)

E0L1sdh <- 
  hclust(E0L1sd, method="ward.D2")

plot(E0L1sdh)

cutree(E0L1sdh, k=2) |> length()


(
  cd <- 
    ggtree(as.dendrogram(E0L1sdh)) %<+%
    tibble(label=as.character(1:54), allele=cutree(E0L1sdh, k=2) |> factor(levels=1:2, labels=c("Late", "Early"))) +
    geom_tippoint(aes(label=label, color=allele), shape=15, show.legend=FALSE) +
    scale_color_manual(values=hcl.colors(2)) +
    labs(title='hclust(*, "ward.D2")') + 
    theme_dendrogram()
)

cd@data
E0L1sdh$order



(
  gg0 <- 
    tibble(Var1=factor(1:54, levels=E0L1sdh$order, ordered=TRUE), hap.prob=ht$hap.prob, allele=cutree(E0L1sdh, k=2) |> factor(levels=1:2, labels=c("Late", "Early"))) |>
    ggplot(aes(x=hap.prob, y=Var1, fill=allele)) + 
    geom_col(show.legend=FALSE) +
    # geom_hline(yintercept=c(1.5, 11.5, 19.5)) + 
    # annotate(geom="text", x=Inf, y=c(1, 6.5, 15.5, 23.5), label=c("Late", "Recombinant\nLate", "Early", "Recombinant\nEarly"), hjust=1) +
    scale_fill_manual(name=NULL, values=hcl.colors(2)) +
    scale_x_continuous(labels=scales::label_percent()) +
    labs(x="Frequency", y=NULL) +
    theme(panel.grid=element_blank())
)

rownames(E0L1) <- 
  1:54

df <- 
  as.data.frame(as.table(E0L1)) |> 
  left_join(y=tibble(Var1=factor(1:54), hap.prob=ht$hap.prob)) |>
  mutate(Freq=factor(Freq, levels=c(0, 1), labels=c("Late", "Early")))

df$Var1 <- 
  factor(df$Var1, levels=E0L1sdh$order, ordered=TRUE)

c(rep("GREB1L", 7), rep("Intergenic", 13), rep("ROCK1", 12))
c(rep("italic", 7), rep("plain", 13), rep("italic", 12))

(
  gg1 <- 
    ggplot(df, aes(x=Var2, y=Var1, fill=Freq)) + 
    geom_tile() +
    geom_vline(xintercept=c(7.5, 21.5), colour="white", linewidth=0.33) +
    # annotate(geom="text", x=c(3.5, 14, 26.5), y=19, colour="white", label=c("italic('GREB1L')", "intergenic~region", "italic('ROCK1')"), parse=TRUE) +
    scale_fill_manual(name=NULL, values=hcl.colors(2)) +
    labs(x="SNP", y=NULL, title=expression(italic('GREB1L')/italic('ROCK1')~Region~(GRR))) +
    theme(axis.text.x=element_text(angle=270, hjust=0, vjust=0.4), panel.grid=element_blank())
)

cd + gg0 + gg1





anti_join()


gt292 <- 
  select(gt292, -bad_snps$name) |>
  rowwise() |>
  mutate(
    perc_gb=(sum(!is.na(c_across(7:298)))/292)*100) |> 
  ungroup()


gb <- 
  select(gt292, code, id, 7:298) |> 
  separate_wider_position(cols=3:294, widths=c(a1=1, a2=1), names_sep="_")


gb <- 
  rename(gb, pop=code, ID=id) |> 
  mutate(PaternalID=0, MaternalID=0, Sex=0, Phenotype=1) |> 
  relocate(587:590, .after=ID)

write_delim(
  mutate(gb, ID=paste0("i", ID)), 
  col_names=FALSE, 
  file="../admixture/gb.ped", 
  na="0")

length(names(gb)[7:590])/2

data.frame(Chromosome=1, SNP=paste0("rs", 10001:10292), GD=0, POS=seq(1, 292000000, 1000000)) |> 
  write_delim(col_names=FALSE, file="../admixture/gb.map")

# conda activate admixture_Env
# plink --file gb --make-bed --out gb
# for K in 1 2 3 4 5 6 7; do seed=$RANDOM; admixture -s $seed -j9 --cv=10 gb.bed $K | tee gb_log${K}.out; done
# grep -h CV gb_log*  > gb_log.txt



gb_cv <- 
  read_delim("../admixture/gb_log.txt", col_names=FALSE) %>% 
  mutate(K=1:nrow(.)) |> 
  select(K, CV_error=X4)

plot(gb_cv)
lines(gb_cv)

tbl2 <- read.table("../admixture/gb.2.Q")
tbl3 <- read.table("../admixture/gb.3.Q")
tbl4 <- read.table("../admixture/gb.4.Q")
tbl5 <- read.table("../admixture/gb.5.Q")

unique(gb$pop)

rownames(tbl2) <- gb$ID
rownames(tbl3) <- gb$ID
rownames(tbl4) <- gb$ID
rownames(tbl5) <- gb$ID

tbl2$pop <- gb$pop
tbl3$pop <- gb$pop
tbl4$pop <- gb$pop
tbl5$pop <- gb$pop


pdf("../admixture/gb_k2_5.pdf", width=13, height=7)
par(mar=c(5, 4, 4, 2) + 0.1, mfrow=c(4, 1))
barplot(t(as.matrix(tbl2[-3])), col=hcl.colors(2), ylab="Ancestry", border=NA, las=2, cex.names=0.5, space=0, main=expression(italic(K)==2), font.main=1)
barplot(t(as.matrix(tbl3[-4])), col=hcl.colors(3), ylab="Ancestry", border=NA, las=2, cex.names=0.5, space=0, main=expression(italic(K)==3), font.main=1)
barplot(t(as.matrix(tbl4[-5])), col=hcl.colors(4), ylab="Ancestry", border=NA, las=2, cex.names=0.5, space=0, main=expression(italic(K)==4*`*`), font.main=1)
barplot(t(as.matrix(tbl5[-6])), col=hcl.colors(5), ylab="Ancestry", border=NA, las=2, cex.names=0.5, space=0, main=expression(italic(K)==5), font.main=1)
dev.off()

# historical
group_by(cl, desc) |> summarise(n_collections=n(), n_individuals=sum(n_individuals))

historical <- 
  filter(cl, grepl("historical", desc)) |> 
  pull(code)

historical <- 
  filter(gb, pop %in% historical)


write_delim(
  mutate(historical, ID=paste0("i", ID)), 
  col_names=FALSE, 
  file="../admixture/historical.ped", 
  na="0")

length(names(gb)[7:590])/2

data.frame(Chromosome=1, SNP=paste0("rs", 10001:10292), GD=0, POS=seq(1, 292000000, 1000000)) |> 
  write_delim(col_names=FALSE, file="../admixture/historical.map")

# conda activate admixture_Env
# plink --file historical --make-bed --out historical
# for K in 1 2 3 4 5 6 7; do seed=$RANDOM; admixture -s $seed -j9 --cv=10 historical.bed $K | tee historical_log${K}.out; done
# grep -h CV historical_log* > historical_log.txt

historical_cv <- 
  read_delim("../admixture/historical_log.txt", col_names=FALSE) %>% 
  mutate(K=1:nrow(.)) |> 
  select(K, CV_error=X4)

plot(historical_cv)
lines(historical_cv)

tbl2_historical <- read.table("../admixture/historical.2.Q")

unique(historical$pop)

rownames(tbl2_historical) <- historical$ID

tbl2_historical$pop <- historical$pop

barplot(t(as.matrix(tbl2_historical[-3])), col=hcl.colors(2), ylab="Ancestry", border=NA, las=2, cex.names=0.5, space=0, main=expression(italic(K)==2*'*'), font.main=1)

tbl2_historical <- 
  left_join(x=rownames_to_column(tbl2_historical, var="id"), y=cl[c(1, 5)], by=join_by(pop==code)) |> 
  column_to_rownames(var="id") |>
  arrange(desc, pop)

barplot(t(as.matrix(tbl2_historical[1:2])), col=hcl.colors(2), ylab="Ancestry", border=NA, names.arg=tbl2_historical$desc, las=2, cex.names=0.5, space=0, main=expression(italic(K)==2*'*'), font.main=1)

tbl2_historicals <- 
  arrange(tbl2_historical, V1) |>
  mutate(
    Q=cut(V1, breaks=c(0, 0.4, 0.6, 1), labels=c("nf ancestry", "hybrid", "sf ancestry"), ordered_result=TRUE))

tbl2_historical[107, ]

table(tbl2_historicals$desc, tbl2_historicals$Q, useNA="ifany")

png("../admixture/historical.png", width=13, height=6, units="in", res=320)
par(mar=c(6, 4, 4, 2) + 0.1, mfrow=c(2, 1))
barplot(t(as.matrix(tbl2_historical[1:2])), col=hcl.colors(2), ylab="Ancestry", border=NA, names.arg=tbl2_historical$pop, las=2, cex.names=0.67, space=0, main=expression(italic(K)==2~Ancestral~Populations), font.main=1)
abline(v=106.5, col="white", lty=1)
mtext(text="nf sample", adj=0.37)
mtext(text="sf sample", adj=0.81)
barplot(t(as.matrix(tbl2_historicals[1:2])), col=hcl.colors(2), ylab="Ancestry", border=NA, names.arg=tbl2_historicals$pop, las=2, cex.names=0.67, space=0, main=expression(Sorted~w*'/'~Ancestry*'-'*Based~Classifications), font.main=1)
abline(h=c(0.4, 0.6), v=c(128.5, 143.5), col="white", lty=1)
mtext(text="nf ancestry", adj=0.37)
mtext(text="hybrid", adj=0.76)
mtext(text="sf ancestry", adj=0.89)
dev.off()

ttt <- 
  rownames_to_column(tbl4, var="id") |>
  mutate(
    Q1=cut(V1, breaks=c(0, 0.8, 1), labels=c(NA, "Q1")),
    Q2=cut(V2, breaks=c(0, 0.8, 1), labels=c(NA, "Q2")),
    Q3=cut(V3, breaks=c(0, 0.8, 1), labels=c(NA, "Q3")),
    Q4=cut(V4, breaks=c(0, 0.8, 1), labels=c(NA, "Q4")))

ttt <- 
  mutate(
    ttt, 
    Q1=if_else(Q1=="Q1", pop, NA),
    Q2=if_else(Q2=="Q2", pop, NA),
    Q3=if_else(Q3=="Q3", pop, NA),
    Q4=if_else(Q4=="Q4", pop, NA),
  )

table(ttt$Q1)
table(ttt$Q2)
table(ttt$Q3)
table(ttt$Q4)

table(gt292$ots_102457_132)

table(filter(gt292, code=="24DG")$ots_102457_132)

gt2af <- function(p2, `2pq`, q2){
  total <- p2 + `2pq` + q2
  p <- (p2 + 0.5*`2pq`)/total
  q <- 1 - p
  c(p=p, q=q)}

gt2af(p2=65, `2pq`=233, q2=166)

table(filter(gt292, code=="24DF")$ots_102457_132)

gt2af(p2=37, `2pq`=43, q2=42)





bad_snps <- 
  read_table("../data-from-Garrett/bad-snps.txt") |> 
  mutate(name=name_repair(name))

bad_snps <- 
  left_join(bad_snps, perc_id)

bad5snps <- 
  anti_join(
    x=bad_snps[1], 
    y=names(gt292)[7:298] |> enframe() |> select(-name), 
    by=join_by(name==value))

bad_snps <- 
  anti_join(
    x=bad_snps[1], 
    y=bad5snps)

length(7:275)

gt269 <- 
  select(gt292, -pull(bad_snps, name)) |>
  rowwise() |>
  mutate(
    perc_gb=(sum(!is.na(c_across(7:275)))/269)*100) |> 
  ungroup()



gb269 <- 
  select(gt269, code, id, 7:275) |> 
  separate_wider_position(cols=3:271, widths=c(a1=1, a2=1), names_sep="_")


gb269 <- 
  rename(gb269, pop=code, ID=id) |> 
  mutate(PaternalID=0, MaternalID=0, Sex=0, Phenotype=1) |> 
  relocate(541:544, .after=ID)

write_delim(
  mutate(gb269, ID=paste0("i", ID)), 
  col_names=FALSE, 
  file="../admixture/gb269.ped", 
  na="0")

length(names(gb269)[7:544])/2

data.frame(Chromosome=1, SNP=paste0("rs", 10001:10269), GD=0, POS=seq(1, 269000000, 1000000)) |> 
  write_delim(col_names=FALSE, file="../admixture/gb269.map")

# conda activate admixture_Env
# plink --file gb269 --make-bed --out gb269
# for K in 1 2 3 4 5 6 7; do seed=$RANDOM; admixture -s $seed -j9 --cv=10 gb269.bed $K | tee gb269_log${K}.out; done
# grep -h CV gb269_log*  > gb269_log.txt



gb269_cv <- 
  read_delim("../admixture/gb269_log.txt", col_names=FALSE) %>% 
  mutate(K=1:nrow(.)) |> 
  select(K, CV_error=X4)

plot(gb269_cv)
lines(gb269_cv)

tbl2_269 <- read.table("../admixture/gb269.2.Q")
tbl3_269 <- read.table("../admixture/gb269.3.Q")


unique(gb269$pop)

rownames(tbl2_269) <- gb269$ID
rownames(tbl3_269) <- gb269$ID

tbl2_269$pop <- gb269$pop
tbl3_269$pop <- gb269$pop


pdf("../admixture/gb_k2_3.pdf", width=13, height=5)
par(mar=c(5, 4, 4, 2) + 0.1, mfrow=c(2, 1))
barplot(t(as.matrix(tbl2_269[-3])), col=hcl.colors(2), ylab="Ancestry", border=NA, las=2, cex.names=0.5, space=0, main=expression(italic(K)==2), font.main=1)
barplot(t(as.matrix(tbl3_269[-4])), col=hcl.colors(3), ylab="Ancestry", border=NA, las=2, cex.names=0.5, space=0, main=expression(italic(K)==3*`*`), font.main=1)
dev.off()

tbl3_P <- 
  read.table("../admixture/gb269.3.P")

tbl3_P <- 
  rowwise(tbl3_P) |> 
  mutate(ssd=(V1-V2)^2 + (V1-V3)^2)

tttt <- 
  rownames_to_column(tbl3_269, var="id") |>
  mutate(
    Q1=cut(V1, breaks=c(0, 0.8, 1), labels=c(NA, "Q1")),
    Q2=cut(V2, breaks=c(0, 0.8, 1), labels=c(NA, "Q2")),
    Q3=cut(V3, breaks=c(0, 0.8, 1), labels=c(NA, "Q3")))

tttt <- 
  mutate(
    tttt, 
    Q1=if_else(Q1=="Q1", pop, NA),
    Q2=if_else(Q2=="Q2", pop, NA),
    Q3=if_else(Q3=="Q3", pop, NA))

table(tttt$Q1)
table(tttt$Q2)
table(tttt$Q3)

table(gt269$ots_100884_287, useNA="ifany")

table(filter(gt292, code=="24DG")$ots_102457_132)

# saveRDS(tibl2s, file="../admixture/3-tibl2s.RDS")


httab <- 
  tibble(
    indx.subj=ht$indx.subj, 
    subj.id=ht$subj.id, 
    hap1code=ht$hap1code, 
    hap2code=ht$hap2code, 
    post=ht$post) |>
  group_by(indx.subj, subj.id) |> 
  slice_max(post) |> 
  ungroup() |> 
  arrange(indx.subj) |>
  mutate(ID=rownames(grr))


str(ht)

ht303 <- 
  tibble(
    hap.code=1:54,
    hap.group=cutree(E0L1sdh, k=2),
    hap.prob=ht$hap.prob)

httab <- 
  full_join(
    x=left_join(x=httab, y=ht303[-3], by=join_by(hap1code==hap.code)) |> rename(hap1group=hap.group), 
    y=left_join(x=httab, y=ht303[-3], by=join_by(hap2code==hap.code)) |> rename(hap2group=hap.group))

tbl2_historicals <- 
  left_join(x=rownames_to_column(tbl2_historicals, var="ID") |> as_tibble(), y=httab) |> 
  unite(col="genotype", hap1group:hap2group, sep="/", remove=FALSE) |>
  column_to_rownames(var="ID")

head(tbl2_historicals)

tbl2_historicals$genotype <- 
  factor(tbl2_historicals$genotype, levels=c("1/1", "1/2", "2/1", "2/2"), labels=c("early/early", "early/late", "early/late", "late/late"))

tbl2_historicals$desc <- 
  gsub(pattern="historical", replacement="sample", tbl2_historicals$desc)

table(tbl2_historicals$desc, tbl2_historicals$Q)
table(tbl2_historicals$desc, tbl2_historicals$genotype)
table(tbl2_historicals$Q, tbl2_historicals$genotype)


HardyWeinberg::HWChisq(c(79, 20, 4)); HardyWeinberg::HWChisq(c(9, 15, 46))

gc2af <- function(`early/early`, `early/late`, `late/late`){
  total <- `early/early` + `early/late` + `late/late`
  p <- (`early/early` + 0.5*`early/late`)/total
  q <- 1 - p
  c(early=round(p, 2), late=round(q, 2))}

rbind(
  `nf sample`=gc2af(79, 20, 4), 
  `sf sample`=gc2af(9, 15, 46))

rbind(
  `nf ancestry`=gc2af(82, 25, 18), 
  `hybrid`=gc2af(2, 4, 9), 
  `sf ancestry`=gc2af(4, 6, 23))


excel_sheets("../data-from-Anya/2009 to 2026 Smolt Trap Chinook DNA sample biodata.xlsx")

st <- 
  read_excel(
    path="../data-from-Anya/2009 to 2026 Smolt Trap Chinook DNA sample biodata.xlsx", 
    sheet="Chinook",
    skip=1, 
    .name_repair=name_repair) |>
  select(sample_date=recovery_date, length=fork_length, mark_status=marked_, id=dna_) |>
  mutate(sample_date=as.Date(sample_date), mark_status="NC", spreadsheet="2009 to 2026 Smolt Trap Chinook DNA sample biodata.xlsx")

table(st$mark_status, useNA="ifany")

mutate(st, day=yday(sample_date))

bio <- 
  bind_rows(bio, st) |> 
  arrange(id)

gt

DRAFT_CHINOOK_MASTER_12_1_2026 <- 
  readRDS("../data-from-Robert/DRAFT_CHINOOK_MASTER_12_1_2026.rds")


ggplot(DRAFT_CHINOOK_MASTER_12_1_2026, aes(x=CWT_AGE, y=SCALE_AGE)) + geom_point() + geom_smooth(method=lm)

table(DRAFT_CHINOOK_MASTER_12_1_2026$ORIGIN, useNA="ifany")

# DRAFT_CHINOOK_MASTER_12_1_2026$ORIGIN <- 
#   na_if(x=DRAFT_CHINOOK_MASTER_12_1_2026$ORIGIN, y="UNK")

table(DRAFT_CHINOOK_MASTER_12_1_2026$SOURCE, useNA="ifany")

table(DRAFT_CHINOOK_MASTER_12_1_2026$CATEGORY, useNA="ifany")

table(DRAFT_CHINOOK_MASTER_12_1_2026$`FORK_LENGTH(cm)`, useNA="ifany")

DRAFT_CHINOOK_MASTER_12_1_2026$`FORK_LENGTH(cm)` <- 
  replace_values(DRAFT_CHINOOK_MASTER_12_1_2026$`FORK_LENGTH(cm)`, c("NA", "unk", "UNK") ~ NA) |>
  as.numeric()

table(DRAFT_CHINOOK_MASTER_12_1_2026$SEX, useNA="ifany")

table(DRAFT_CHINOOK_MASTER_12_1_2026$AD, useNA="ifany")

table(DRAFT_CHINOOK_MASTER_12_1_2026$CWT_AGE, useNA="ifany")

table(DRAFT_CHINOOK_MASTER_12_1_2026$SCALE_AGE, useNA="ifany")

DRAFT_CHINOOK_MASTER_12_1_2026$SCALE_AGE <- 
  replace_values(
    DRAFT_CHINOOK_MASTER_12_1_2026$SCALE_AGE, 
    c("NA", "UNK") ~ NA) |>
  as.numeric()

table(DRAFT_CHINOOK_MASTER_12_1_2026$COMPOSITE_AGE, useNA="ifany")

DRAFT_CHINOOK_MASTER_12_1_2026$COMPOSITE_AGE <- 
  replace_values(
    DRAFT_CHINOOK_MASTER_12_1_2026$COMPOSITE_AGE, 
    c("NA", "UNK") ~ NA) |>
  as.numeric()

table(DRAFT_CHINOOK_MASTER_12_1_2026$`DNA#`, useNA="ifany")

DRAFT_CHINOOK_MASTER_12_1_2026$`DNA#`<- 
  replace_values(
    DRAFT_CHINOOK_MASTER_12_1_2026$`DNA#`, 
    c("", "NA", "NS", "PV1", "PV2") ~ NA,
    "O9CS28" ~ "09CS0028")

table(DRAFT_CHINOOK_MASTER_12_1_2026$`WET_WEIGHT(g)`, useNA="ifany")

table(DRAFT_CHINOOK_MASTER_12_1_2026$`EVISCERATED_WEIGHT(g)`, useNA="ifany")

table(DRAFT_CHINOOK_MASTER_12_1_2026$`EGG_WEIGHT(g)`, useNA="ifany")

table(DRAFT_CHINOOK_MASTER_12_1_2026$SECTION, useNA="ifany")

DRAFT_CHINOOK_MASTER_12_1_2026$SECTION <- 
  replace_values(
    DRAFT_CHINOOK_MASTER_12_1_2026$SECTION, 
    "NA" ~ NA)


glimpse(DRAFT_CHINOOK_MASTER_12_1_2026)

filter(cl, desc %in% c("carcasses", "smolt trap", "estuary juvs")) |> 
  arrange(desc(year), desc) %>%
  print(n=nrow(.))


