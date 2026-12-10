int __must_check pci_request_region(struct pci_dev *, int, const char *);
int pci_alloc_irq_vectors(struct pci_dev *dev, unsigned int min_vecs,
int pci_irq_vector(struct pci_dev *dev, unsigned int nr);
int __must_check pci_resize_resource(struct pci_dev *dev, int i, int size);
