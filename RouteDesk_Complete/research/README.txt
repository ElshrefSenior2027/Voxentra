Original training sources from the five-product CFPB experiment. The packaged
classifier is the calibrated Linear SVM that was selected in that training
experiment, with a probability aggregation wrapper for the three operational
departments. These sources are included for research provenance and are not
needed for the running web application.

For an exact recreation of the original experiment, use these scripts together
with the original Complaint_Routing_Pro project's data/previous_groups.csv,
models/previous_classifier.joblib, and the original CFPB CSV archive supplied
previously. The large historical training files and raw corpus are not included
in this standalone application. See the original scripts for arguments.
The root evaluate_department.py can reevaluate the supplied trained model on
the fixed, held-out test using the original archive and bundled manifest.
