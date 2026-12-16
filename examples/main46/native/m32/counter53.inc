        // Compute graph-side counts independently from the resident scheduler.
        uint32_t g4=0, g8=0, g16=0, g32=0;
        const auto total_rows=static_cast<size_t>(rows);
        for(size_t start=0; start<total_rows; ){
            const size_t n=std::min<size_t>(total_rows-start,32);
            std::array<uint32_t,experts> low{}, high{};
            for(size_t i=0;i<n*slots;++i){
                const auto id=uint32_t(ids[start*slots+i]);
                require(id<experts,"route histogram");
                ++(i<16*slots ? low : high)[id];
            }
            bool join=false;
            if(n==32) for(size_t i=0;i<experts;++i)
                if(low[i]==16 && high[i]==16){ join=true; break; }
            for(size_t i=0;i<experts;++i){
                const unsigned hits=low[i]+(join?high[i]:0);
                g32+=hits/32;
                g16+=(hits%32)/16;
                g8+=(hits%16)/8;
                g4+=(hits%8)/4;
            }
            start+=join?32:std::min<size_t>(16,n);
        }
