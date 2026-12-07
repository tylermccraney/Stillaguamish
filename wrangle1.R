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

saveRDS(gt33, "../data/gt33.rds")


gt298 <- 
  select(gt, 1:4, 6:7, 339, 41:338) |>
  filter(perc_gb>=75, ifi_score<=2.5, is.na(excluded_from_analysis)) |>
  select(-excluded_from_analysis)

saveRDS(gt298, "../data/gt298.rds")

perc_id <- 
  (colSums(!is.na(gt298[7:304]))/nrow(gt298))*100

perc_id <- 
  enframe(perc_id)

bad_snps <- 
  read_table("../data-from-Garrett/bad-snps.txt") |> 
  mutate(name=name_repair(name))

bad_snps <- 
  left_join(
    x=bind_rows(bad_snps, filter(perc_id, value<75)[1]) |> distinct(), 
    y=perc_id)

good_snps <- 
  anti_join(
    x=perc_id[1], 
    y=bad_snps[1]) |>
  pull(name)


gt269 <- 
  select(gt298, 1:6, all_of(good_snps)) |>
  rowwise() |>
  mutate(
    perc_gb=(sum(!is.na(c_across(7:275)))/269)*100) |> 
  ungroup()

saveRDS(gt269, "../data/gt269.rds")

# all GRR markers above 75% threshold
(colSums(!is.na(gt33[7:39]))/nrow(gt33))*100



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

gt269

DRAFT_CHINOOK_MASTER_12_1_2026 <- 
  readRDS("../data-from-Robert/DRAFT_CHINOOK_MASTER_12_1_2026.rds")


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

ggplot(DRAFT_CHINOOK_MASTER_12_1_2026, aes(x=cwt_age, y=scale_age)) + 
  geom_count() +
  scale_size_continuous(breaks=c(1, 10, 100, 400, 800))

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

names(DRAFT_CHINOOK_MASTER_12_1_2026) <-
  name_repair(names=names(DRAFT_CHINOOK_MASTER_12_1_2026))

bio2 <- 
  bind_rows(
  DRAFT_CHINOOK_MASTER_12_1_2026=rename(DRAFT_CHINOOK_MASTER_12_1_2026, id=dna_, length=fork_length_cm_, pit=pittag_), 
  bio=bio, 
  .id="dataset") |> 
  as_tibble()

 
bio2 <- 
  mutate(bio2, date=recovery_date) |>
  mutate(date=if_else(is.na(recovery_date), sample_date, recovery_date)) |> 
  relocate(date, .after=year) |> 
  arrange(date, id) |>
  filter(!is.na(id))

bio2U <- distinct(bio2, id, .keep_all=TRUE)

bio2D <- anti_join(bio2, bio2U)

# make sure we're not losing any info by blindly filtering duplicates
bind_rows(
  bio2D=bio2D, 
  bio2U=left_join(select(bio2D, id), bio2U), 
  .id="duplicate") |> 
  arrange(id) %>% 
  select(where(~ !all(is.na(.x), na.rm=TRUE))) |>
  view()


names(bio2U) |> as.data.frame()

bioc <- 
  bio2U |>
  select(
    date, id, pit, cwt, jawtag, origin, category, spawn_type,
    sex, sex_field, length, mark_status, ad, tag_status, 
    section, reach, r_code, r_code_name, river_mile_upper_, river_mile_lower_, 
    cwt_age, scale_age, composite_age, genetic_assignment, probability, 
    dataset, spreadsheet, comments)

table(bioc$origin, useNA="ifany")
table(bioc$category, useNA="ifany")
table(bioc$spawn_type, useNA="ifany")
table(bioc$sex, useNA="ifany")
table(bioc$sex_field, useNA="ifany")

table(bioc$mark_status, useNA="ifany")
table(bioc$ad, useNA="ifany")
table(bioc$mark_status, bioc$ad, useNA="ifany")

# 0 overlap in variables, so we'll use unite()
bioc <- 
  unite(bioc, col=ad_clip, mark_status:ad, sep="", na.rm=TRUE) |>
  mutate(ad_clip=na_if(x=ad_clip, y=""))

table(bioc$ad_clip, useNA="ifany")

bioc$ad_clip <- 
  replace_values(
    bioc$ad_clip, 
    c("AD", "Y") ~ "TRUE",
    c("N", "NC") ~ "FALSE",
    "UNK" ~ NA) |>
  as.logical()

table(bioc$tag_status, useNA="ifany") 
table(bioc$section, useNA="ifany")
table(bioc$reach, useNA="ifany")

bioc$reach <- 
  replace_values(
    bioc$reach, 
    ".53" ~ "0.53",
    "NA" ~ NA) |>
  as.numeric()

table(bioc$r_code, useNA="ifany")
table(bioc$r_code_name, useNA="ifany")
table(bioc$river_mile_upper_, useNA="ifany")
table(bioc$river_mile_lower_, useNA="ifany") 
table(bioc$cwt_age, useNA="ifany")
table(bioc$scale_age, useNA="ifany")
table(bioc$composite_age, useNA="ifany")

bioc <- select(bioc, -cwt_age, -scale_age)

table(bioc$genetic_assignment, useNA="ifany")
table(bioc$dataset, useNA="ifany")
table(bioc$spreadsheet, useNA="ifany")

bioc <- 
  replace_na(bioc, list(spreadsheet="DRAFT_CHINOOK_MASTER_12_1_2026.rds")) |>
  select(-dataset)

table(bioc$comments, useNA="ifany")

bioc <- 
  mutate(bioc, code=str_extract(string=id, pattern="^\\w{4}")) |> 
  relocate(code, .before=id)

saveRDS(bioc, "../data/bioc.rds")


css <- 
  filter(cl, desc %in% c("carcasses", "smolt trap", "estuary juvs")) |> 
  arrange(desc(year), desc) |>
  select(-sample_desc_srs, -igeno_files)

bioss <- 
  left_join(x=css, y=bioc) |> 
  filter(!is.na(id)) |> 
  select(-n_individuals, -green_db_collection_code_desc, -pit, -spawn_type, -sex_field)

saveRDS(bioss, "../data/bioss.rds")

gt269ss <- 
  left_join(x=select(bioss, id), y=gt269) |> 
  filter(!is.na(code))

saveRDS(gt269ss, "../data/gt269ss.rds")

gt298ss <- 
  left_join(x=select(bioss, id), y=gt298) |> 
  filter(!is.na(code))

saveRDS(gt298ss, "../data/gt298ss.rds")

gt33ss <- 
  left_join(x=select(bioss, id), y=gt33) |> 
  filter(!is.na(code))

saveRDS(gt33ss, "../data/gt33ss.rds")
