library(tidyverse)
library(sequoia)
library(ASRgenomics)

bio <- readRDS("../data/bioss.rds")
g269 <- readRDS("../data/gt269ss.rds")
g298 <- readRDS("../data/gt298ss.rds")
g33 <- readRDS("../data/gt33ss.rds")

bad_snps <- names(g298)[!names(g298) %in% names(g269)]

rm(g269)

g298 %>%
  select(where(~any(grepl("-", .x, fixed=TRUE)))) %>%
  glimpse()

g298$ots_128757_61r <- gsub(pattern="-", replacement="G", x=g298$ots_128757_61r)
g298$ots_gdh_81x <- gsub(pattern="-", replacement="T", x=g298$ots_gdh_81x)
g298$ots_ots311_101x <- gsub(pattern="-", replacement="G", x=g298$ots_ots311_101x)
g298$ots_rfc2_558 <- gsub(pattern="-", replacement="G", x=g298$ots_rfc2_558)
g298$ots_u2305_63 <- gsub(pattern="-", replacement="C", x=g298$ots_u2305_63)
g298$ots_pigh_105 <- gsub(pattern="-", replacement="G", x=g298$ots_pigh_105)
g298$ots_u07_17_373 <- gsub(pattern="-", replacement="G", x=g298$ots_u07_17_373)
g298$ots_vatf_251 <- gsub(pattern="-", replacement="A", x=g298$ots_vatf_251)


ss <- 
  group_by(g298, code) |> 
  count() |> 
  ungroup() |> 
  left_join(distinct(bio, code, .keep_all=TRUE)) |> 
  select(1:4) |> 
  arrange(year, desc) |>
  filter(!code %in% c("12CP", "13BF", "17DC", "19DJ"))

carcas <- filter(g298, code %in% filter(ss, desc=="carcasses")$code)
smolts <- filter(g298, code %in% filter(ss, desc=="smolt trap")$code)

g <- 
  snp.recode(
    M=as.matrix(column_to_rownames(carcas[-2:-6], var="id")), 
    recoding="ATGCto012")

snpstats <- SnpStats(g$Mrecode, Plot=FALSE)

as.data.frame(snpstats) |> 
  rownames_to_column("ID") |> 
  ggplot(mapping=aes(x=Mis)) + 
  geom_histogram() + 
  geom_vline(xintercept=0.25, linetype="dashed", colour="red") +
  labs(x="proportion of missing genotypes per SNP")


snpstats <- 
  as.data.frame(snpstats) %>%
  mutate(p=p.adjust(HWE.p, method="BH"))

snpstats |> 
  rownames_to_column("ID") |> 
  ggplot(mapping=aes(x=p)) + 
  geom_histogram(bins=100) + 
  # scale_x_sqrt() +
  geom_vline(xintercept=0.05, linetype="dashed", colour="red") +
  labs(x="Benjamini-Hochberg (FDR) adjusted HWE p-value")

as.data.frame(snpstats) |> 
  ggplot(aes(y=Mis, x=p)) + 
  geom_vline(xintercept=0.05, linetype="dashed", colour="red") +
  geom_point() +
  labs(x="Benjamini-Hochberg (FDR) adjusted HWE p-value")


p75maf5hwe <-
  as.data.frame(snpstats) |> 
  rownames_to_column("ID") %>%
  filter(Mis<0.25, p>0.05, AF<0.95) |>
  as_tibble()

p75maf5hwe$locus <- 
  gsub(pattern="\\w{4}$", replacement="", p75maf5hwe$ID)

good_snps <- filter(p75maf5hwe, !locus %in% bad_snps) |> pull(locus)


d <- 
  bind_rows(carcas, smolts) |> 
  arrange(id) |>
  select(1:6, all_of(good_snps)) |>
  left_join(y=ss[-2:-3]) |>
  relocate(desc, .after=code)

lh <- 
  right_join(x=bio, y=select(d, code, desc, id, ots_sexy3_1)) |>
  mutate(year=year(date)) |>
  select(
    Life_history=desc, ID=id, Sex=ots_sexy3_1, BirthYear=year, BY.min=year, BY.max=year, 
    age=composite_age, sex, length, date)

# Recode F,M as 1,2.
lh$Sex <- 
  factor(lh$Sex, levels=c("XX", "XY"), labels=c(1, 2)) |> 
  as.character() |> 
  as.integer()

lh$sex <- 
  factor(lh$sex, levels=c("F", "M"), labels=c(1, 2)) |> 
  as.character() |> 
  as.integer()

lh <- 
  mutate(lh, Sex=if_else(condition=is.na(Sex), true=sex, false=Sex, missing=sex)) |> 
  select(-sex)

lh$Life_history <- 
  gsub(pattern=" trap", replacement="", lh$Life_history) |>
  gsub(pattern="carcasses", replacement="adult")

sbounds <- 
  filter(lh, Life_history=="smolt") |> 
  mutate(day=yday(date)) |>
  group_by(day) |>
  summarise(
    lowerFL=quantile(length, probs=0.0005, na.rm=TRUE), 
    medFL=median(length, na.rm=TRUE), 
    upperFL=quantile(length, probs=0.9995, na.rm=TRUE)) 


filter(lh, Life_history=="smolt") |> 
  mutate(day=yday(date)) |>
  left_join(y=sbounds) |>
  ggplot(aes(x=day)) +
  # geom_smooth(aes(y=medFL), method="glm", method.args=list(family=gaussian(link="log")), formula=y~x, se=FALSE) +
  # geom_smooth(aes(y=upperFL), method="glm", method.args=list(family=gaussian(link="log")), formula=y~x, se=FALSE, linetype="dotted") +
  geom_point(aes(y=length), shape=1) +
  geom_hline(yintercept=100, linetype="dashed", colour="red") +
  facet_wrap(vars(BirthYear), ncol=1)

# yearling defined as >100 mm before day 150
lh <- 
  mutate(
    lh, 
    day=yday(date), 
    yearling=if_else(
      Life_history=="smolt" & length>=100 & day<150, 
      true=TRUE, 
      false=FALSE) |> 
      replace_na(FALSE))

lh <- 
  mutate(
    lh, 
    age=if_else(yearling==TRUE, true=1, false=age)) |>
  mutate(
    age=if_else(Life_history=="smolt" & yearling==FALSE, true=0, false=age))
    
lh

lh <- 
  mutate(
    lh, 
    BirthYear=if_else(
      Life_history=="smolt", 
      true=BirthYear-1, 
      false=BirthYear-age, 
      missing=BirthYear)) |>
  mutate(
    BirthYear=if_else(
      yearling==TRUE, 
      true=BirthYear-age, 
      false=BirthYear, 
      missing=BirthYear))

lh <- 
  mutate(lh, BY.min=BY.min-6, BY.max=BY.max-2) |> 
  mutate(
    BY.min=if_else(is.na(BirthYear), true=BY.min, false=NA), 
    BY.max=if_else(is.na(BirthYear), true=BY.max, false=NA))

group_by(lh, Life_history, age, Sex) |> 
  summarise(n=n(), minFL=min(length, na.rm=TRUE), maxFL=max(length, na.rm=TRUE))


rm(g)

g <- 
  snp.recode(
    M=as.matrix(column_to_rownames(d[-2:-7], var="id")), 
    recoding="ATGCto012")

CheckGeno(g$Mrecode, Return="excl")

dup1 <- 
  sequoia(
    GenoM=g$Mrecode, 
    LifeHistData=mutate(as.data.frame(lh[2:6]), ID=factor(ID), BirthYear=as.integer(BirthYear), BY.min=as.integer(BY.min), BY.max=as.integer(BY.max)), 
    Module="dup", 
    quiet="verbose", 
    Plot=FALSE)

dup1$DupGenotype

# filter duplicates
du <- filter(d, !id %in% dup1$DupGenotype$ID2[-2])

lhu <- filter(lh, !ID %in% dup1$DupGenotype$ID2[-2])

gu <- 
  snp.recode(
    M=as.matrix(column_to_rownames(du[-2:-7], var="id")), 
    recoding="ATGCto012")

# 
par1 <- 
  sequoia(
    GenoM=gu$Mrecode, 
    LifeHistData=mutate(as.data.frame(lhu[2:6]), ID=factor(ID), BirthYear=as.integer(BirthYear), BY.min=as.integer(BY.min), BY.max=as.integer(BY.max)), 
    Module="par",
    quiet="verbose", 
    args.AP=list(MinAgeParent=2, MaxAgeParent=6),
    Plot=FALSE)

# 
lhu <- left_join(x=lhu, y=select(bio, ID=id, code))

by17 <- filter(lhu, code %in% c("17DD", "18CD"))

by19 <- filter(lhu, code %in% c("19DK", "20EH"))

by20 <- filter(lhu, code %in% c("20EI", "21CB"))

by21 <- filter(lhu, code %in% c("21CC", "22DM"))

by22 <- filter(lhu, code %in% c("22DN", "23DR"))

by23 <- filter(lhu, code %in% c("23DQ", "24DI"))

by24 <- filter(lhu, code %in% c("24DJ", "25EG"))

by25 <- filter(lhu, code %in% c("25EH", "26EE"))

ss

gm17 <- gu$Mrecode[by17$ID, ]
gm19 <- gu$Mrecode[by19$ID, ]
gm20 <- gu$Mrecode[by20$ID, ]
gm21 <- gu$Mrecode[by21$ID, ]
gm22 <- gu$Mrecode[by22$ID, ]
gm23 <- gu$Mrecode[by23$ID, ]
gm24 <- gu$Mrecode[by24$ID, ]
gm25 <- gu$Mrecode[by25$ID, ]

lh17 <- mutate(as.data.frame(by17[2:6]), ID=factor(ID), BirthYear=as.integer(BirthYear), BY.min=as.integer(BY.min), BY.max=as.integer(BY.max)) %>% select(where(~!all(is.na(.x))))
lh19 <- mutate(as.data.frame(by19[2:6]), ID=factor(ID), BirthYear=as.integer(BirthYear), BY.min=as.integer(BY.min), BY.max=as.integer(BY.max)) %>% select(where(~!all(is.na(.x))))
lh20 <- mutate(as.data.frame(by20[2:6]), ID=factor(ID), BirthYear=as.integer(BirthYear), BY.min=as.integer(BY.min), BY.max=as.integer(BY.max)) %>% select(where(~!all(is.na(.x))))
lh21 <- mutate(as.data.frame(by21[2:6]), ID=factor(ID), BirthYear=as.integer(BirthYear), BY.min=as.integer(BY.min), BY.max=as.integer(BY.max)) %>% select(where(~!all(is.na(.x))))
lh22 <- mutate(as.data.frame(by22[2:6]), ID=factor(ID), BirthYear=as.integer(BirthYear), BY.min=as.integer(BY.min), BY.max=as.integer(BY.max)) %>% select(where(~!all(is.na(.x))))
lh23 <- mutate(as.data.frame(by23[2:6]), ID=factor(ID), BirthYear=as.integer(BirthYear), BY.min=as.integer(BY.min), BY.max=as.integer(BY.max)) %>% select(where(~!all(is.na(.x))))
lh24 <- mutate(as.data.frame(by24[2:6]), ID=factor(ID), BirthYear=as.integer(BirthYear), BY.min=as.integer(BY.min), BY.max=as.integer(BY.max)) %>% select(where(~!all(is.na(.x))))
lh25 <- mutate(as.data.frame(by25[2:6]), ID=factor(ID), BirthYear=as.integer(BirthYear), BY.min=as.integer(BY.min), BY.max=as.integer(BY.max)) %>% select(where(~!all(is.na(.x))))

# ped17 <- sequoia(GenoM=gm17, LifeHistData=lh17, Module="ped", quiet="verbose", args.AP=list(MinAgeParent=2, MaxAgeParent=6), Plot=FALSE)
# ped19 <- sequoia(GenoM=gm19, LifeHistData=lh19, Module="ped", quiet="verbose", args.AP=list(MinAgeParent=2, MaxAgeParent=6), Plot=FALSE)
# ped20 <- sequoia(GenoM=gm20, LifeHistData=lh20, Module="ped", quiet="verbose", args.AP=list(MinAgeParent=2, MaxAgeParent=6), Plot=FALSE)
# ped21 <- sequoia(GenoM=gm21, LifeHistData=lh21, Module="ped", quiet="verbose", args.AP=list(MinAgeParent=2, MaxAgeParent=6), Plot=FALSE)
# ped22 <- sequoia(GenoM=gm22, LifeHistData=lh22, Module="ped", quiet="verbose", args.AP=list(MinAgeParent=2, MaxAgeParent=6), Plot=FALSE)
# ped23 <- sequoia(GenoM=gm23, LifeHistData=lh23, Module="ped", quiet="verbose", args.AP=list(MinAgeParent=2, MaxAgeParent=6), Plot=FALSE)
# ped24 <- sequoia(GenoM=gm24, LifeHistData=lh24, Module="ped", quiet="verbose", args.AP=list(MinAgeParent=2, MaxAgeParent=6), Plot=FALSE)
# ped25 <- sequoia(GenoM=gm25, LifeHistData=lh25, Module="ped", quiet="verbose", args.AP=list(MinAgeParent=2, MaxAgeParent=6), Plot=FALSE)

# saveRDS(ped17, "../data/ped17.rds")
# saveRDS(ped19, "../data/ped19.rds")
# saveRDS(ped20, "../data/ped20.rds")
# saveRDS(ped21, "../data/ped21.rds")
# saveRDS(ped22, "../data/ped22.rds")
# saveRDS(ped23, "../data/ped23.rds")
# saveRDS(ped24, "../data/ped24.rds")
# saveRDS(ped25, "../data/ped25.rds")

ped17 <- readRDS("../data/ped17.rds")
ped19 <- readRDS("../data/ped19.rds")
ped20 <- readRDS("../data/ped20.rds")
ped21 <- readRDS("../data/ped21.rds")
ped22 <- readRDS("../data/ped22.rds")
ped23 <- readRDS("../data/ped23.rds")
ped24 <- readRDS("../data/ped24.rds")
ped25 <- readRDS("../data/ped25.rds")

as_tibble(ped17$PedigreePar) %>% filter(!if_all(2:9, is.na)) %>% print(n=nrow(.))
as_tibble(ped19$PedigreePar) %>% filter(!if_all(2:9, is.na)) %>% print(n=nrow(.))
as_tibble(ped20$PedigreePar) %>% filter(!if_all(2:9, is.na)) %>% print(n=nrow(.))
as_tibble(ped21$PedigreePar) %>% filter(!if_all(2:9, is.na)) %>% print(n=nrow(.))
as_tibble(ped22$PedigreePar) %>% filter(!if_all(2:9, is.na)) %>% print(n=nrow(.))
as_tibble(ped23$PedigreePar) %>% filter(!if_all(2:9, is.na)) %>% print(n=nrow(.))
as_tibble(ped24$PedigreePar) %>% filter(!if_all(2:9, is.na)) %>% print(n=nrow(.))
as_tibble(ped25$PedigreePar) %>% filter(!if_all(2:9, is.na)) %>% print(n=nrow(.))

SS <- 
  bind_rows(
    `2017`=table(as_tibble(ped17$PedigreePar)$dam) |> enframe() |> mutate(value=as.integer(value), sex="F"),
    `2019`=table(as_tibble(ped19$PedigreePar)$dam) |> enframe() |> mutate(value=as.integer(value), sex="F"),
    `2020`=table(as_tibble(ped20$PedigreePar)$dam) |> enframe() |> mutate(value=as.integer(value), sex="F"),
    `2021`=table(as_tibble(ped21$PedigreePar)$dam) |> enframe() |> mutate(value=as.integer(value), sex="F"),
    `2022`=table(as_tibble(ped22$PedigreePar)$dam) |> enframe() |> mutate(value=as.integer(value), sex="F"),
    `2023`=table(as_tibble(ped23$PedigreePar)$dam) |> enframe() |> mutate(value=as.integer(value), sex="F"),
    `2024`=table(as_tibble(ped24$PedigreePar)$dam) |> enframe() |> mutate(value=as.integer(value), sex="F"),
    `2025`=table(as_tibble(ped25$PedigreePar)$dam) |> enframe() |> mutate(value=as.integer(value), sex="F"),
    `2017`=table(as_tibble(ped17$PedigreePar)$sire) |> enframe() |> mutate(value=as.integer(value), sex="M"),
    `2019`=table(as_tibble(ped19$PedigreePar)$sire) |> enframe() |> mutate(value=as.integer(value), sex="M"),
    `2020`=table(as_tibble(ped20$PedigreePar)$sire) |> enframe() |> mutate(value=as.integer(value), sex="M"),
    `2021`=table(as_tibble(ped21$PedigreePar)$sire) |> enframe() |> mutate(value=as.integer(value), sex="M"),
    `2022`=table(as_tibble(ped22$PedigreePar)$sire) |> enframe() |> mutate(value=as.integer(value), sex="M"),
    `2023`=table(as_tibble(ped23$PedigreePar)$sire) |> enframe() |> mutate(value=as.integer(value), sex="M"),
    `2024`=table(as_tibble(ped24$PedigreePar)$sire) |> enframe() |> mutate(value=as.integer(value), sex="M"),
    `2025`=table(as_tibble(ped25$PedigreePar)$sire) |> enframe() |> mutate(value=as.integer(value), sex="M"),
    .id="brood_year") |>
  rename(id=name, n_offspring=value)

SS <-
  inner_join(x=SS, y=select(bio, date, id, origin, length, section, reach, r_code, r_code_name, river_mile_upper=river_mile_upper_, river_mile_lower=river_mile_lower_)) |>
  left_join(y=select(lhu, id=ID, age, day)) |>
  arrange(date, section, reach, id)

SS

glimpse(SS)

saveRDS(SS, "../data/ss.rds")

write_csv(SS, "../data/ss.csv")

# eda
ggplot(SS, aes(x=day, y=n_offspring, fill=origin)) + 
  geom_col(width=1) + 
  scale_fill_discrete(name="Successful\nSpawners") +
  facet_wrap(vars(brood_year), ncol=1, scales="free_y") +
  labs(y="number of offspring (free scale)")

filter(SS, !is.na(section)) |> 
  ggplot(aes(x=factor(reach), y=n_offspring, fill=origin)) + 
  geom_col() +
  scale_fill_discrete(name="Successful\nSpawners") +
  facet_wrap(vars(section), ncol=1, scales="free_y") +
  labs(x="reach", y="number of offspring (free scale)")
