CC=g++
OPERA=../opera
CFLAGS=-Wall -O2 -g -std=gnu++11 -I$(OPERA)

htsim_sirius: sirius_main.cpp $(OPERA)/libhtsim.a
	$(CC) $(CFLAGS) sirius_main.cpp $(OPERA)/libhtsim.a -o htsim_sirius

clean:
	rm -f htsim_sirius
