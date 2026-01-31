# إنشاء مجلد للبيانات
!mkdir -p arabic_data
!cd arabic_data


# جمع مصادر بيانات عربية متنوعة
# 1. ويكيبيديا العربية
!wget https://dumps.wikimedia.org/arwiki/latest/arwiki-latest-pages-articles.xml.bz2


!pip install wikiextractor


!python -m wikiextractor.WikiExtractor arwiki-latest-pages-articles.xml.bz2 --output arabic_wiki --json




!pip install datasets!pip install matplotlib-venn

!pip install cartopy

!apt-get -qq install -y libfluidsynth1

# https://pypi.python.org/pypi/libarchive
!apt-get -qq install -y libarchive-dev && pip install -U libarchive
import libarchive

# https://pypi.python.org/pypi/pydot
!apt-get -qq install -y graphviz && pip install pydot
import pydot

